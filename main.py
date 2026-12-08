import sys, argparse, torch
import gc
sys.path.append("src/")
import os
import numpy as np
import os.path as osp
import networkx as nx
from torch_geometric.loader import DataLoader
from utils.data_convert import generate_samples
from src.model.CataST import CataST
from src.model.anchor_based_shared_prior import (
    AnchorBasedSharedPriorInitializer,
)
from src.dataer.SpatioTemporalDataset import SpatioTemporalDataset
from utils.initialize import init, seed_anything, init_log
from utils.common_tools import mkdirs, load_best_model
from src.trainer.default_trainer import train, test_model


def _ensure_catast_shared_prior_anchors(args, inputs):
    if args.method != "CataST" or args.year != args.begin_year:
        return

    shared_prior_cfg = getattr(args, "anchor_based_shared_prior", None)
    if shared_prior_cfg is None:
        shared_prior_cfg = {}
        vars(args)["anchor_based_shared_prior"] = shared_prior_cfg

    shared_prior_path = shared_prior_cfg.get("shared_prior_path", "shared_prior_anchors.pt")
    if not osp.isabs(shared_prior_path):
        shared_prior_path = osp.join(args.path, shared_prior_path)
        shared_prior_cfg["shared_prior_path"] = shared_prior_path

    num_anchors = CataST._compute_num_anchors_from_initial_period_nodes(args)
    svd_rank = int(shared_prior_cfg.get("svd_rank", num_anchors))
    expected_shape = (num_anchors, svd_rank)
    expected_node_feature_shape = (int(args.base_node_size), svd_rank)
    use_aligned_prior_coordinates = bool(shared_prior_cfg.get("use_aligned_prior_coordinates", True))
    randomize_anchor_coordinates = bool(shared_prior_cfg.get("randomize_anchor_coordinates", False))

    def _initial_period_observation_matrix():
        train_x = np.asarray(inputs["train_x"])
        node_count = int(args.base_node_size)
        if train_x.ndim != 3:
            raise ValueError(f"FastData train_x must be 3D, got shape {train_x.shape}.")
        if train_x.shape[-1] == node_count:
            observation_matrix_np = train_x.transpose(2, 0, 1).reshape(node_count, -1)
        elif train_x.shape[1] == node_count:
            observation_matrix_np = train_x.transpose(1, 0, 2).reshape(node_count, -1)
        else:
            raise ValueError(
                f"Cannot align FastData train_x shape {train_x.shape} with first-year node count {node_count}."
            )
        return torch.as_tensor(observation_matrix_np, dtype=torch.float32)

    if randomize_anchor_coordinates:
        if not use_aligned_prior_coordinates:
            args.logger.info(
                "[*] CataST random anchor_coordinates enabled and aligned prior disabled; skip shared-prior anchor fitting."
            )
            return

        needs_prior_subspace = True
        if osp.exists(shared_prior_path):
            try:
                payload = torch.load(shared_prior_path, map_location="cpu")
                aligned_prior_coordinates = payload.get("aligned_prior_coordinates", None)
                needs_prior_subspace = aligned_prior_coordinates is None or tuple(aligned_prior_coordinates.shape) != expected_node_feature_shape
            except Exception:
                needs_prior_subspace = True

        if not needs_prior_subspace:
            args.logger.info(
                "[*] CataST aligned prior coordinates found: %s, K=%d, r=%d; anchor_coordinates will be random.",
                shared_prior_path,
                num_anchors,
                svd_rank,
            )
            return

        initial_period_observations = _initial_period_observation_matrix()
        args.logger.info(
            "[*] Fitting CataST aligned prior coordinates only from FastData train_x: X=%s, K=%d, r=%d, save=%s",
            tuple(initial_period_observations.shape),
            num_anchors,
            svd_rank,
            shared_prior_path,
        )
        U, S = AnchorBasedSharedPriorInitializer.truncated_svd(
            initial_period_observations,
            svd_rank,
            method=shared_prior_cfg.get("svd_method", "auto"),
            oversample=int(shared_prior_cfg.get("svd_oversample", 16)),
            niter=int(shared_prior_cfg.get("svd_niter", 2)),
        )
        aligned_prior_coordinates = AnchorBasedSharedPriorInitializer._pad_last_dim(U[:, :svd_rank], svd_rank)
        aligned_prior_coordinates = torch.nn.functional.normalize(aligned_prior_coordinates, p=2, dim=-1)
        singular_values = AnchorBasedSharedPriorInitializer._pad_last_dim(S[:svd_rank], svd_rank)
        save_dir = osp.dirname(osp.abspath(shared_prior_path))
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        torch.save(
            {
                "aligned_prior_coordinates": aligned_prior_coordinates.detach().cpu(),
                "singular_values": singular_values.detach().cpu(),
                "num_anchors": torch.tensor(num_anchors, dtype=torch.long),
                "svd_rank": torch.tensor(svd_rank, dtype=torch.long),
            },
            shared_prior_path,
        )
        return

    needs_fit = True
    if osp.exists(shared_prior_path):
        try:
            payload = torch.load(shared_prior_path, map_location="cpu")
            anchor_coordinates = payload.get("anchor_coordinates", None)
            aligned_prior_coordinates = payload.get("aligned_prior_coordinates", None)
            needs_fit = anchor_coordinates is None or tuple(anchor_coordinates.shape) != expected_shape
            if use_aligned_prior_coordinates:
                needs_fit = (
                    needs_fit
                    or aligned_prior_coordinates is None
                    or tuple(aligned_prior_coordinates.shape) != expected_node_feature_shape
                )
        except Exception:
            needs_fit = True

    if not needs_fit:
        args.logger.info(
            "[*] CataST shared-prior anchors found: %s, K=%d, r=%d",
            shared_prior_path,
            num_anchors,
            svd_rank,
        )
        return

    initial_period_observations = _initial_period_observation_matrix()

    args.logger.info(
        "[*] Fitting CataST shared-prior anchors from FastData train_x: X=%s, K=%d, r=%d, cluster=%s, save=%s",
        tuple(initial_period_observations.shape),
        num_anchors,
        svd_rank,
        shared_prior_cfg.get("cluster_method", "kmeans"),
        shared_prior_path,
    )
    AnchorBasedSharedPriorInitializer(
        save_path=shared_prior_path,
        num_iters=int(shared_prior_cfg.get("kmeans_num_iters", 50)),
        seed=int(shared_prior_cfg.get("seed", getattr(args, "seed", 42))),
        n_init=int(shared_prior_cfg.get("kmeans_n_init", 10)),
        empty_cluster_strategy=shared_prior_cfg.get("kmeans_empty_cluster_strategy", "farthest"),
        svd_method=shared_prior_cfg.get("svd_method", "auto"),
        svd_oversample=int(shared_prior_cfg.get("svd_oversample", 16)),
        svd_niter=int(shared_prior_cfg.get("svd_niter", 2)),
        cluster_method=shared_prior_cfg.get("cluster_method", "kmeans"),
    ).fit(
        initial_period_observations,
        num_anchors,
        svd_rank=svd_rank,
        edge_index=inputs["edge_index"] if "edge_index" in inputs else None,
    )


def _cleanup_cuda_memory(args):
    if not (
        torch.cuda.is_available()
        and isinstance(getattr(args, "device", None), torch.device)
        and args.device.type == "cuda"
    ):
        return

    vars(args)["adj"] = None
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(args.device)


def main(args):
    args.logger.info("params : %s", vars(args))
    args.result = {"3":{" MAE":{}, "MAPE":{}, "RMSE":{}}, "6":{" MAE":{}, "MAPE":{}, "RMSE":{}}, "12":{" MAE":{}, "MAPE":{}, "RMSE":{}}, "Avg":{" MAE":{}, "MAPE":{}, "RMSE":{}}}
    mkdirs(args.save_data_path)
    vars(args)["graph_size_list"] = []

    for year in range(args.begin_year, args.end_year+1): 
            
        graph = nx.from_numpy_array(np.load(osp.join(args.graph_path, str(year)+"_adj.npz"))["x"])
        
        if year == args.begin_year:
            vars(args)["init_graph_size"] = graph.number_of_nodes()
            vars(args)["subgraph"] = graph
            vars(args)["base_node_size"] = graph.number_of_nodes()
        else:
            vars(args)["init_graph_size"] = args.graph_size

        vars(args)["graph_size"] = graph.number_of_nodes()
        vars(args)["year"] = year
        args.graph_size_list.append(graph.number_of_nodes())
        
        if args.data_process:
            raw_x = np.load(osp.join(args.raw_data_path, str(year)+".npz"))["x"]
            inputs = generate_samples(
                int(getattr(args, "process_days", 31)),
                osp.join(args.save_data_path, str(year)),
                raw_x,
                graph,
                x_len=int(getattr(args, "x_len", 12)),
                y_len=int(getattr(args, "y_len", 12)),
                val_test_mix=False,
                normalization=getattr(args, "normalization", "split"),
                few_shot_train_rate=getattr(args, "few_shot_train_rate", None),
                few_shot_train_start_rate=getattr(args, "few_shot_train_start_rate", 0.0),
            )
        else:
            inputs = np.load(osp.join(args.save_data_path, str(year)+".npz"), allow_pickle=True)

        _ensure_catast_shared_prior_anchors(args, inputs)
        
        args.logger.info("[*] Year {} load from {}.npz".format(args.year, osp.join(args.save_data_path, str(year))))
        
        vars(args)["adj"] = None

        if year == args.begin_year and args.load_first_year:
            model, _ = load_best_model(args)
            num_workers = int(getattr(args, "num_workers", 16))
            pin_memory = bool(getattr(args, "pin_memory", True))
            test_loader = DataLoader(SpatioTemporalDataset(inputs, "test"), batch_size=args.batch_size, shuffle=False, pin_memory=pin_memory, num_workers=num_workers)
            test_model(model, args, test_loader, pin_memory)
            del inputs
            _cleanup_cuda_memory(args)
            continue
        
        if args.train:
            train(inputs, args)
        else:
            model, _= load_best_model(args)
            num_workers = int(getattr(args, "num_workers", 16))
            pin_memory = bool(getattr(args, "pin_memory", True))
            test_loader = DataLoader(SpatioTemporalDataset(inputs, "test"), batch_size=args.batch_size, shuffle=False, pin_memory=pin_memory, num_workers=num_workers)
            test_model(model, args, test_loader, pin_memory)

        del inputs
        _cleanup_cuda_memory(args)
        
    args.logger.info("\n\n")
    for i in ["3", "6", "12", "Avg"]:
        for j in [" MAE", "RMSE", "MAPE"]:
            info = ""
            info_list = []
            for year in range(args.begin_year, args.end_year+1):
                if i in args.result:
                    if j in args.result[i]:
                        if year in args.result[i][j]:
                            info += "{:>10.2f}\t".format(args.result[i][j][year])
                            info_list.append(args.result[i][j][year])
            args.logger.info("{:<4}\t{}\t".format(i, j) + info + "\t{:>8.2f}".format(np.mean(info_list)))

    total_time = 0
    for year in range(args.begin_year, args.end_year+1):
        if year in args.result:
            info = "year\t{:<4}\ttotal_time\t{:>10.4f}\taverage_time\t{:>10.4f}\tepoch\t{}".format(year, args.result[year]["total_time"], args.result[year]["average_time"], args.result[year]['epoch_num'])
            total_time += args.result[year]["total_time"]
            args.logger.info(info)
    args.logger.info("total time: {:.4f}".format(total_time))


if __name__ == "__main__":
    current_pid = os.getpid()
    print(f"当前进程号(PID): {current_pid}")
    parser = argparse.ArgumentParser(formatter_class = argparse.RawTextHelpFormatter)
    parser.add_argument("--conf", type = str, default = "conf/CataST/CataST_PEMS.json")
    parser.add_argument("--seed", type = int, default = None)
    parser.add_argument("--paral", type = int, default = 0)
    parser.add_argument("--gpuid", type = int, default = None)
    parser.add_argument("--logname", type = str, default = "info")
    parser.add_argument("--method", type = str, default = "CataST", choices=["CataST"])
    parser.add_argument("--load_first_year", type = int, default = 0, help="0: training first year, 1: load from model path of first year")
    parser.add_argument("--first_year_model_path", type = str, default = "", help='specify a pretrained model root')
    parser.add_argument("--save_predictions", type=int, default=1, help="1: save test predictions for comparative failure analysis")
    parser.add_argument("--prediction_save_dir", type=str, default="", help="Directory for saved prediction npz files; empty uses current run path")
    args = parser.parse_args()
    cli_overrides = {
        token[2:].split("=", 1)[0].replace("-", "_")
        for token in sys.argv[1:]
        if token.startswith("--") and len(token) > 2
    }
    vars(args)["_cli_overrides"] = cli_overrides
    vars(args)["methods"] = {'CataST': CataST}
    init(args)
    if args.gpuid is None:
        vars(args)["gpuid"] = 0
    vars(args)["device"] = torch.device("cuda:{}".format(args.gpuid)) if torch.cuda.is_available() and args.gpuid != -1 else "cpu"
    seed_anything(args.seed)
    init_log(args)
    main(args)
