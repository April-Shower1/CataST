import tqdm
import numpy as np
from pathlib import Path


DATASET_STEPS_PER_DAY = {
    "PEMS": 288,  # 5 minutes
    "CA": 96,    # 15 minutes after LargeST resampling
}


def _infer_dataset_name(savepath):
    parts = [part.upper() for part in Path(savepath).parts]
    for dataset_name in DATASET_STEPS_PER_DAY:
        if dataset_name in parts:
            return dataset_name
    return None


def z_score(data, mean=None, std=None):
    """
    Calculate the standardized value of the data, that is, subtract the mean from the data 
    and divide it by the standard deviation to ensure that the data follows a standard normal distribution in a statistical sense
    """
    if data.size == 0:
        return data
    if mean is None:
        mean = np.mean(data)
    if std is None:
        std = np.std(data)
    return (data - mean) / (std + 1e-8)


def generate_dataset(data, idx, x_len=12, y_len=12):
    """"
    Generates a dataset of input x and output y from the input data at the given index idx
    """
    res = data[idx]  
    node_size = data.shape[1] 
    t = len(idx)-1
    idic = 0
    x_index, y_index = [], [] 
    
    for i in tqdm.tqdm(range(t, 0, -1)):
        if i-x_len-y_len>=0:
            x_index.extend(list(range(i-x_len-y_len, i-y_len)))
            y_index.extend(list(range(i-y_len, i)))

    x_index = np.asarray(x_index, dtype=np.int64)
    y_index = np.asarray(y_index, dtype=np.int64)
    if x_index.size == 0:
        empty_x = np.empty((0, x_len, node_size), dtype=res.dtype)
        empty_y = np.empty((0, y_len, node_size), dtype=res.dtype)
        return empty_x, empty_y
    x = res[x_index].reshape((-1, x_len, node_size)) 
    y = res[y_index].reshape((-1, y_len, node_size))
    
    return x, y


def generate_samples(
    days,
    savepath,
    data,
    graph,
    x_len=12,
    y_len=12,
    train_rate=0.6,
    val_rate=0.2,
    test_rate=0.2,
    val_test_mix=False,
    normalization="split",
    few_shot_train_rate=None,
    few_shot_train_start_rate=0.0,
):
    """
    Generate training, validation and test datasets and save them as .npz files
    """
    edge_index = np.array(list(graph.edges)).T  
    del graph
    
    dataset_name = _infer_dataset_name(savepath)
    steps_per_day = DATASET_STEPS_PER_DAY.get(dataset_name)
    if steps_per_day is not None and days is not None:
        data = data[0:int(days) * steps_per_day, :]
    
    t, n = data.shape[0], data.shape[1]
    train_idx = [i for i in range(int(t*train_rate))]
    # train_idx = [i for i in range(int(t*0.2))]
    # if few_shot_train_rate is not None:
    #     few_shot_start = int(t * float(few_shot_train_start_rate))
    #     few_shot_end = few_shot_start + int(t * float(few_shot_train_rate))
    #     train_idx = [i for i in range(few_shot_start, min(few_shot_end, t))]
    val_idx = [i for i in range(int(t*train_rate), int(t*(train_rate+val_rate)))]
    test_idx = [i for i in range(int(t*(train_rate+val_rate)), t)]
    
    train_x, train_y = generate_dataset(data, train_idx, x_len=x_len, y_len=y_len)
    val_x, val_y = generate_dataset(data, val_idx, x_len=x_len, y_len=y_len)
    test_x, test_y = generate_dataset(data, test_idx, x_len=x_len, y_len=y_len)
    
    if val_test_mix:
        val_test_x = np.concatenate((val_x, test_x), 0) 
        val_test_y = np.concatenate((val_y, test_y), 0)  
        val_test_idx = np.arange(val_x.shape[0]+test_x.shape[0]) 
        np.random.shuffle(val_test_idx) 
        val_x, val_y = val_test_x[val_test_idx[:int(t*val_rate)]], val_test_y[val_test_idx[:int(t*val_rate)]]  
        test_x, test_y = val_test_x[val_test_idx[int(t*val_rate):]], val_test_y[val_test_idx[int(t*val_rate):]]

    if normalization == "train":
        mean_train = np.mean(train_x)
        std_train = np.std(train_x)
        train_x = z_score(train_x, mean_train, std_train)
        val_x = z_score(val_x, mean_train, std_train)
        test_x = z_score(test_x, mean_train, std_train)
    elif normalization == "split":
        # Historical behavior: align EAC by standardizing each split independently.
        train_x = z_score(train_x)
        val_x = z_score(val_x)
        test_x = z_score(test_x)
    else:
        raise ValueError(f"Unsupported normalization mode: {normalization}")

    np.savez(savepath, train_x=train_x, train_y=train_y, val_x=val_x, val_y=val_y, test_x=test_x, test_y=test_y, edge_index=edge_index)
    
    data = {"train_x":train_x, "train_y":train_y, "val_x":val_x, "val_y":val_y, "test_x":test_x, "test_y":test_y, "edge_index":edge_index}
    return data
