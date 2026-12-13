from typing import Callable, ParamSpec, TypeVar, cast
from functools import cache as _cache
from collections import defaultdict as dd
from collections.abc import Iterable
from accelerate import Accelerator
from constants_and_types import *
import pandas as pd
import torch
import pickle
import os

# a small wrapper around functools cache that fixes the function signature bug
# written by Claude, 13/12/2026
P = ParamSpec("P")
R = TypeVar("R")

def cache(func: Callable[P, R]) -> Callable[P, R]:
    return cast(Callable[P, R], _cache(func))

### ML RELATED ###

def get_save_dir(path, model_name):
    """
        Returns the checkpoint save directory.
    """

    return f"{path}/model_saves/{model_name}_checkpoint"

def save_state_and_config(config: ConfigObject, accelerator: Accelerator):
    """
        Saves a model and the related config.
    """
    # define save location
    path = config.PATH
    model_name = config.model_name
    save_directory = get_save_dir(path, model_name)

    # save the model
    accelerator.save_state(output_dir=save_directory)

    # save the config
    with open(f"{save_directory}/{CONFIG_FILE_NAME}", "wb") as file:
        pickle.dump(config, file)


def try_loading_config(config: ConfigObject):
    """
        Checks if a checkpoint exists and loads the config it if it does.
    """

    # define save location
    path = config.PATH
    model_name = config.model_name
    save_directory = get_save_dir(path, model_name)

    # check if the config exists and load it
    config_file_path = f"{save_directory}/{CONFIG_FILE_NAME}"

    if os.path.isfile(config_file_path):
        # redefine the config
        with open(f"{save_directory}/{CONFIG_FILE_NAME}", "rb") as file:
            config = pickle.load(file)
            print("Loaded config from file, config may be different.")
    else:
        print("Did not load config from file")
    
    return config

def try_loading_state(config: ConfigObject, accelerator: Accelerator):
    """
        Checks if a checkpoint exists and loads it if it does.
    """

    # define save location
    path = config.PATH
    model_name = config.model_name
    save_directory = get_save_dir(path, model_name)

    # try loading the state
    if os.path.isfile(save_directory):
        accelerator.load_state(input_dir=save_directory)

def format_for_pytorch_geo(to_format, new_shape=None, new_type=torch.float):
    """
        Formats a list into a tensor in the format pytorch geometric expects.
    """
    tensor = torch.tensor(to_format)
    
    if new_shape is not None:
        tensor = tensor.reshape(new_shape)
    
    return tensor.t().contiguous().type(new_type)   

### NON-ML ###

def size_signature(set_to_count: set):
    """
        Takes in a set of tuples.

        Gives the number of tuples of various lengths.

        Useful for debugging.
    """

    freqs = dd(int)

    for item in set_to_count:
        freqs[len(item)] += 1
    
    return sorted(freqs.items())

def color_function(start: int, end: int):
    """
        Edge coloring piecewise function.

        Swapping both crossing types is the same as
        multiplying by -1. 

        See master's notes: The Garbali-Gauss construction.
    """
    start_is_positive = start > 0
    end_is_positive = end > 0

    match (start_is_positive, end_is_positive):
        case (False, False):
            return -2
        case (False, True):
            return -1
        case (True, False):
            return 1
        case (True, True):
            return 2
    
    raise Exception(f"Invalid edge type ({start},{end}).")

def inverse_color_function(color: int):
    "The inverse of color function"

    match color:
        case -2:
            return (-1, -1)
        case -1:
            return (-1, 1)
        case 1:
            return (1, -1)
        case 2:
            return (1, 1)

    raise Exception("Invalid color given")

# takes the color (a,b) and gives you (b,a)
def reverse_edge_color(color: int):
    if abs(color) == 1:
        return -color
    
    return color

def show_list_diff(list1: list, list2: list):
    """
        Highlights differences between two lists.

        Useful for debugging.
    """

    START_COLOR = "\033[93m"
    END_COLOR = "\033[0m"

    # avoid mutations
    list1 = list(list1)
    list2 = list(list2)

    # pad the lists to be the same length
    len_diff = len(list1) - len(list2)

    if len_diff < 0:
        list1 += [" " for x in range(abs(len_diff))]
    elif len_diff > 0:
        list2 += [" " for x in range(abs(len_diff))]

    # display the lists
    display1 = "["
    display2 = "["

    for item1, item2 in zip(list1, list2):
        to_add_1 = str(item1)
        to_add_2 = str(item2)

        diff = len(to_add_1) - len(to_add_2)
        if diff < 0:
            to_add_1 += " "*abs(diff)
        elif diff > 0:
            to_add_2 += " "*abs(diff)

        if item1 != item2:
            to_add_1 = f"{START_COLOR}{to_add_1}{END_COLOR}"
            to_add_2 = f"{START_COLOR}{to_add_2}{END_COLOR}"
        
        display1 += f"{to_add_1}, "
        display2 += f"{to_add_2}, "
    
    print(display1[:-2]+"]")
    print(display2[:-2]+"]")

def cyclic_shift(to_shift: list, n: int = 1):
    """
        Takes a lift and cylicly shifts the lift by n places right.

        By default, n=1.
    """

    return [
        to_shift[(x-n)%len(to_shift)] for x in range(len(to_shift))
    ]

def unzip(iterable: Iterable, num_lists_expected: int = 2):
    """
        The inverse of the default python zip function.

        Returns a list of lists.
    """

    final_lists = [[] for x in range(num_lists_expected)]

    for item in iterable:
        for pos, x in enumerate(item):
            final_lists[pos].append(x)

    return final_lists

def pad_list(list_to_pad: list, desired_length: int, padding_element=0, strict=False):
    """
        Pads a list to be a desired length. 
        Assumes that `len(list_to_pad) <= desired_length` already.
    """

    # sanity check
    if len(list_to_pad) > desired_length:
        raise Exception(f"Expected list of at most length {desired_length} but got one of length {len(list_to_pad)}")

    remaining_length = desired_length - len(list_to_pad)

    return list_to_pad + [padding_element for x in range(remaining_length)]

def sort_knots(knots: list[Knot]):
    """
        Sorts a list of knots by crossing count,
        with `knot_id` as a tiebreaker.
    """

    return sorted(
        knots,
        key=lambda x: (len(x.pd_code), x.knot_id) # use knot id for tie breaker
    )

def sort_tensor_by_indices(to_sort: torch.Tensor, indices: torch.Tensor):
    """
        Takes in an n x ... tensor and an n x 1 (or length-n) tensor of indices.
        Returns the tensor with the outermost dimension sorted by the order of indices.

        A roughly equivalent expression for lists
        is `unzip(sort(zip(indices, to_sort)))[1]`.

        This function was written by Claude, 8/12/2026. 
        It replaced a less general version that I had borrowed from stackoverflow.
        Honestly this should be a default part of torch imo.
    """
    assert to_sort.shape[0] == indices.shape[0]
    assert indices.numel() == indices.shape[0], "expected one index per row"

    # permutation that puts the indices in ascending order
    order = torch.argsort(indices.reshape(-1), stable=True)

    # apply it to the outermost dimension only; works for any rank
    return to_sort[order.to(to_sort.device)]

def save_tensor_as_csv(to_save: torch.Tensor, folder: str, filename: str):
    """
        Takes in a tensor and saves it as a csv at the desired location.

        The tensor can be 1, 2, or 3 dimensional. If it has shape `(A, B, C)`
        then it will be reshaped to `(A*B, C)` before saving.

        The folder is created if it doesn't exist. 
        `filename` should not include `.csv`, this is automatically appended.
    """

    to_save = to_save.detach().cpu()
    
    if to_save.ndim == 1:
       to_save = torch.atleast_2d(to_save)

    elif to_save.ndim == 3:
        # reshape as in docstring
        A, B, C = to_save.shape
        to_save = to_save.reshape(A*B, C)

    elif to_save.ndim > 3:
        raise Exception("Only dimensions 1, 2, and 3 are supported")
    
    filepath = f"{folder}/{filename}.csv"

    if not os.path.exists(folder):
        os.mkdir(folder)

    to_save = to_save.numpy()
    df = pd.DataFrame(to_save)
    df.to_csv(filepath, index=False, header=False)