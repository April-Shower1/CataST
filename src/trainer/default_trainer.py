import torch
import numpy as np
import os.path as osp
from torch import optim
from datetime import datetime
from torch_geometric.utils import to_dense_batch
from torch_geometric.loader import DataLoader
from dataer.SpatioTemporalDataset import SpatioTemporalDataset
from utils.metric import cal_metric, masked_mae_np, MAE_torch, mask_np
from utils.common_tools import mkdirs, load_best_model


def _masked_mean_np(values, valid_mask, axis=None):
    valid_count = np.sum(valid_mask, axis=axis)
    value_sum = np.sum(values * valid_mask, axis=axis)
    return np.divide(
        value_sum,
        valid_count,
        out=np.zeros_like(value_sum, dtype=np.float32),
        where=valid_count > 0,
    )


def _get_from_mapping(mapping, key, default=None):
    if mapping is None:
        return default
    if isinstance(mapping, dict):
        return mapping.get(key, default)
    return getattr(mapping, key, default)


def _forward_model(model, data, args, adj):
    return model(data)


def _validation_selection_loss_np(y_true, y_pred, args):
    selection_cfg = _get_from_mapping(args, "validation_selection", None)
    if not bool(_get_from_mapping(selection_cfg, "enabled", False)):
        return masked_mae_np(y_true, y_pred, 0)

    horizons = _get_from_mapping(selection_cfg, "horizons", [3, 6, 12])
    weights = _get_from_mapping(selection_cfg, "weights", None)
    if weights is None:
        weights = [1.0] * len(horizons)
    if len(weights) != len(horizons):
        raise ValueError("validation_selection.weights must match validation_selection.horizons.")

    score = 0.0
    weight_sum = 0.0
    for horizon, weight in zip(horizons, weights):
        horizon_idx = int(horizon) - 1
        if horizon_idx < 0 or horizon_idx >= y_true.shape[-1]:
            raise ValueError(
                f"validation_selection horizon {horizon} is outside prediction length {y_true.shape[-1]}."
            )
        weight = float(weight)
        if weight <= 0:
            continue
        score += weight * masked_mae_np(
            y_true[..., horizon_idx : horizon_idx + 1],
            y_pred[..., horizon_idx : horizon_idx + 1],
            0,
        )
        weight_sum += weight

    if weight_sum <= 0:
        return masked_mae_np(y_true, y_pred, 0)
    return score / weight_sum


def _save_test_predictions_for_analysis(args, truth, pred):
    """
    Save baseline test predictions in the same format as V8 failure analysis.

    Shapes:
    - prediction/label/abs_error: [num_samples, num_nodes, horizon]
    - node_mae: [num_nodes]
    - node_horizon_mae: [num_nodes, horizon]
    - sample_node_mae: [num_samples, num_nodes]
    """
    save_dir = getattr(args, "prediction_save_dir", "")
    if not save_dir:
        save_dir = osp.join(args.path, "predictions")
    mkdirs(save_dir)

    valid_mask = mask_np(truth, 0).astype(np.float32)
    abs_error = np.abs(pred - truth).astype(np.float32)
    node_mae = _masked_mean_np(abs_error, valid_mask, axis=(0, 2))
    node_horizon_mae = _masked_mean_np(abs_error, valid_mask, axis=0)
    horizon_mae = _masked_mean_np(abs_error, valid_mask, axis=(0, 1))
    sample_node_mae = _masked_mean_np(abs_error, valid_mask, axis=2)

    valid_node = np.sum(valid_mask, axis=(0, 2)) > 0
    ranked_nodes = np.argsort(-node_mae)
    ranked_nodes = ranked_nodes[valid_node[ranked_nodes]]

    save_path = osp.join(save_dir, f"{args.year}_{args.method}_test_predictions.npz")
    np.savez_compressed(
        save_path,
        prediction=pred.astype(np.float32),
        label=truth.astype(np.float32),
        abs_error=abs_error,
        valid_mask=valid_mask,
        node_mae=node_mae.astype(np.float32),
        node_horizon_mae=node_horizon_mae.astype(np.float32),
        horizon_mae=horizon_mae.astype(np.float32),
        sample_node_mae=sample_node_mae.astype(np.float32),
        worst_node_ids=ranked_nodes.astype(np.int64),
        year=np.array(args.year, dtype=np.int64),
        horizon=np.array(pred.shape[2], dtype=np.int64),
        method=np.array(args.method),
    )
    args.logger.info("[*] saved test predictions for analysis: %s", save_path)


def train(inputs, args):
    path = osp.join(args.path, str(args.year))
    mkdirs(path)

    num_workers = int(getattr(args, "num_workers", 16))
    pin_memory = bool(getattr(args, "pin_memory", True))
    train_loader = DataLoader(SpatioTemporalDataset(inputs, "train"), batch_size=args.batch_size, shuffle=True, pin_memory=pin_memory, num_workers=num_workers)
    val_loader = DataLoader(SpatioTemporalDataset(inputs, "val"), batch_size=args.batch_size, shuffle=False, pin_memory=pin_memory, num_workers=num_workers)
    test_loader = DataLoader(SpatioTemporalDataset(inputs, "test"), batch_size=args.batch_size, shuffle=False, pin_memory=pin_memory, num_workers=num_workers)
    vars(args)["sub_adj"] = vars(args)["adj"] 
    
    args.logger.info("[*] Year " + str(args.year) + " Dataset load!")

    if args.init == True and args.year > args.begin_year:
        CSTL_model, _  = load_best_model(args) 
        model = CSTL_model
        model.freeze_for_continual_learning()
        
    else:
        CSTL_model = args.methods[args.method](args).to(args.device)  
        model = CSTL_model

    model.count_parameters()
    
    for name, param in model.named_parameters():
        print(f"Parameter: {name} | Shape: {param.shape} | Requires Grad: {param.requires_grad}")
    
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)

    args.logger.info("[*] Year " + str(args.year) + " Training start")
    lowest_validation_loss = 1e7
    counter = 0
    patience = 30
    model.train()
    use_time = []
    
    for epoch in range(args.epoch):
        
        start_time = datetime.now()
        
        cn = 0
        training_loss = 0.0
        for batch_idx, data in enumerate(train_loader):
            if epoch == 0 and batch_idx == 0:
                args.logger.info("node number {}".format(data.x.shape))
            data = data.to(args.device, non_blocking=pin_memory)
            optimizer.zero_grad()
            pred = _forward_model(model, data, args, args.sub_adj)
            
            loss = MAE_torch(pred, data.y, 0.0)
            if hasattr(model, "get_regularization_loss"):
                loss = loss + model.get_regularization_loss()
            
            training_loss += float(loss)
            cn += 1
            
            loss.backward()
            optimizer.step()
        
        if epoch == 0:
            total_time = (datetime.now() - start_time).total_seconds()
        else:
            total_time += (datetime.now() - start_time).total_seconds()
        use_time.append((datetime.now() - start_time).total_seconds())
        training_loss = training_loss / cn 
        
        validation_loss = 0.0
        validation_selection_loss = 0.0
        cn = 0
        with torch.no_grad():
            for batch_idx, data in enumerate(val_loader):
                data = data.to(args.device, non_blocking=pin_memory)
                pred = _forward_model(model, data, args, args.sub_adj)
                y_np = data.y.cpu().data.numpy()
                pred_np = pred.cpu().data.numpy()
                loss = masked_mae_np(y_np, pred_np, 0)
                selection_loss = _validation_selection_loss_np(y_np, pred_np, args)
                validation_loss += float(loss)
                validation_selection_loss += float(selection_loss)
                cn += 1
        validation_loss = float(validation_loss/cn)
        validation_selection_loss = float(validation_selection_loss/cn)

        if bool(_get_from_mapping(_get_from_mapping(args, "validation_selection", None), "enabled", False)):
            args.logger.info(
                f"epoch:{epoch}, training loss:{training_loss:.4f} "
                f"validation loss:{validation_loss:.4f} selection loss:{validation_selection_loss:.4f}"
            )
        else:
            args.logger.info(f"epoch:{epoch}, training loss:{training_loss:.4f} validation loss:{validation_loss:.4f}")
        
        model_selection_loss = validation_selection_loss
        if model_selection_loss <= lowest_validation_loss:
            counter = 0
            lowest_validation_loss = round(model_selection_loss, 4)
            torch.save({'model_state_dict': model.state_dict()}, osp.join(path, str(round(model_selection_loss,4))+".pkl"))
        else:
            counter += 1
            if counter > patience:
                break
        
    best_model_path = osp.join(path, str(lowest_validation_loss)+".pkl")
    best_model = model
    
    best_model.load_state_dict(torch.load(best_model_path, args.device)["model_state_dict"])
    best_model = best_model.to(args.device)
    
    test_model(best_model, args, test_loader, True)
    args.result[args.year] = {"total_time": total_time, "average_time": sum(use_time)/len(use_time), "epoch_num": epoch+1}
    args.logger.info("Finished optimization, total time:{:.2f} s, best model:{}".format(total_time, best_model_path))


def test_model(model, args, testset, pin_memory):
    model.eval()
    pred_ = []
    truth_ = []
    loss = 0.0
    with torch.no_grad():
        cn = 0
        for data in testset:
            data = data.to(args.device, non_blocking=pin_memory)
            pred = _forward_model(model, data, args, args.adj)
            loss += MAE_torch(pred, data.y, 0.0)
            pred, _ = to_dense_batch(pred, batch=data.batch)
            data.y, _ = to_dense_batch(data.y, batch=data.batch)
            pred_.append(pred.cpu().data.numpy())
            truth_.append(data.y.cpu().data.numpy())
            cn += 1
        loss = loss / cn
        args.logger.info("[*] loss:{:.4f}".format(loss))
        pred_ = np.concatenate(pred_, 0)
        truth_ = np.concatenate(truth_, 0)
        cal_metric(truth_, pred_, args)
        if bool(getattr(args, "save_predictions", 0)):
            _save_test_predictions_for_analysis(args, truth_, pred_)
