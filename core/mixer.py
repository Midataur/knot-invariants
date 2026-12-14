from typing import NamedTuple, Literal
from collections.abc import Callable
from constants_and_types import *
from pd_transformations import *
from utilities import cache
from pd_utils import *
import random
import functools
import math

INFINITY = float("inf")

### UTILITIES ###

class MoveData(NamedTuple):
    """
        Stores the data of a legal Reidemeister move.

        ``transformation_func`` is a partial function that takes in only ``pd_code``,
        because the other arguments have been predetermined. The second value in the tuple is
        the number of crossings there will be after applying the move.
    """

    transformation_func: Callable[[PDCode], PDCode]
    num_crossings_after_application: int
    move_type: Literal["twist", "untwist", "poke", "unpoke", "yang-baxter"]

@cache
def get_valid_edge_moves(
        pd_code: PDCode, 
        edge_pos: int, 
        max_crossings: int | float = float("inf")
    ) -> list[MoveData]:
    """
        Takes in a pd_code and an edge label and returns all Reidemeister moves
        that can be performed involving that edge.

        Returns a list of moves. Specifically, the returned list is a list of move_data types.

        If `max_crossings` is specified then this function will never return moves that would take
        you above the maximum crossing count.
    """

    moves = []
    edge_label = pd_code[edge_pos]

    num_nodes = len(pd_code)//EDGES_PER_NODE

    # get the faces
    faces = [get_ordered_face(pd_code, edge_pos, direction) for direction in (LEFT, RIGHT)]

    # add the twist moves
    if num_nodes + TWIST_CHANGE <= max_crossings:
        for option1 in (UNDERCROSSING, OVERCROSSING):
            for option2 in (-1, 1):
                # create the partial function
                partial_move = functools.partial(
                    twist, 
                    edge_label=edge_label, 
                    over_under=option1,
                    node_sign=option2
                )

                # add the move
                moves.append(
                    MoveData(
                        transformation_func=partial_move, 
                        num_crossings_after_application=num_nodes+TWIST_CHANGE,
                        move_type="twist"
                    ) 
                )

    # add the untwist moves
    for face in faces:
        if len(face) == 1: # check that it's actually untwistable
            node_number = edge_pos//EDGES_PER_NODE

            partial_move = functools.partial(
                untwist,
                node_number=node_number
            )

            moves.append(
                MoveData(
                    transformation_func=partial_move, 
                    num_crossings_after_application=num_nodes+UNTWIST_CHANGE,
                    move_type="untwist"
                )
            )
    
    # add the poke moves
    if num_nodes + POKE_CHANGE <= max_crossings:
        for face in faces:
            for second_edge_label in face.keys():
                second_edge_pos = pd_code.index(second_edge_label)

                # disallow poking edges with themselves, since this breaks things.
                # these moves are just two twists anyway.
                if edge_label != second_edge_label:
                    for parity in (-1, 1):
                        partial_move = functools.partial(
                            poke,
                            edge_1_pos=edge_pos,
                            edge_2_pos=second_edge_pos,
                            parity=parity
                        )

                        moves.append(
                            MoveData(
                                transformation_func=partial_move,
                                num_crossings_after_application=num_nodes+POKE_CHANGE,
                                move_type="poke"
                            )
                        )

    # add the unpoke moves
    source, target = get_edge_positions_in_code(pd_code, edge_label)

    start_node = source//EDGES_PER_NODE
    end_node = target//EDGES_PER_NODE

    if pd_can_unpoke(pd_code, start_node, end_node):
        partial_move = functools.partial(
            unpoke,
            node_1_number=start_node,
            node_2_number=end_node
        )

        moves.append(
            MoveData(
                transformation_func=partial_move,
                num_crossings_after_application=num_nodes+UNPOKE_CHANGE,
                move_type="unpoke"
            )
        )

    # add the yang baxter moves
    for face in faces:
        potential_triangle = list(face.keys())

        # check that this is genuinely a triangle,
        # ie. has three sides and three corners

        # check sides
        if len(potential_triangle) != 3:
            continue
        
        # check corners
        corners = set()

        for label in potential_triangle:
            positions = get_edge_positions_in_code(pd_code, label)

            for pos in positions:
                corners.add(
                    tuple(get_node(pd_code, pos//EDGES_PER_NODE))
                )
        
        if len(corners) != 3:
            continue

        # alright let's try
        # returns a non-None value if the triangle is valid
        if yb_information(pd_code, potential_triangle) is not None:
            partial_move = functools.partial(
                yang_baxter,
                triangle=potential_triangle,
            )

            moves.append(
                MoveData(
                    transformation_func=partial_move,
                    num_crossings_after_application=num_nodes+YB_CHANGE,
                    move_type="yang-baxter"
                )
            )

    # make sure we don't go below zero crossings
    moves = list(filter(
        lambda x: x.num_crossings_after_application > 0,
        moves
    ))

    return moves

### HAMILTONIANS AND TEMPERATURE CURVES ###

# a hamiltonian takes in a pd_code and a move (of type MoveData) and returns a number
# a temp curve takes in a current_step value and some parameters and returns a positive number

def crossing_hamiltonian(pd_code: PDCode, move: MoveData | None = None):
    """
        Returns the number of crossings in a code.
        If a move is given, returns `num_crossings_after_application`.
        Otherwise, returns the number of crossings in the node.
    """

    if move is not None:
        return move.num_crossings_after_application

    return len(pd_code)//EDGES_PER_NODE

def simple_linear_curve(current_step: int, max_temp: float, max_val: int):
    return (max_val - current_step)*max_temp

def constant_curve(current_step: int, temperature: int):
    return temperature

### ACTUAL PROCESSES ###

def random_symmetry(pd_code: PDCode, symmetry_type: str) -> PDCode:
    """Takes a pd code and a symmetry group and randomly applies something in that group."""

    random_symmetry = random.choice(SYMMETRY_GROUP[symmetry_type])

    return random_symmetry(pd_code)

def random_relabel_and_reorder(pd_code: PDCode, max_crossings: int | None = None):
    """
        Preforms a random relabelling of the edges and a reordering of the crossings.
    """

    # set max_crossings appropriately
    num_crossings_in_code = len(pd_code)//EDGES_PER_NODE
    max_crossings = max_crossings if max_crossings is not None else num_crossings_in_code

    # sanity check
    if num_crossings_in_code > max_crossings:
        raise Exception(
            f"The provided pd_code has {num_crossings_in_code} but max_crossings is {max_crossings}"
        )

    # put the code into standard form
    pd_code = pd_canonical_form(pd_code)

    # get a random edge label bijection
    num_edge_labels_needed = max_crossings*2 # once incoming once outgoing
    random_bijection = list(range(num_edge_labels_needed))
    random.shuffle(random_bijection)

    pd_code = [random_bijection[x] for x in pd_code]

    # randomly reorder the nodes
    num_nodes = len(pd_code)//EDGES_PER_NODE
    nodes = [get_node(pd_code, x) for x in range(num_nodes)]

    random.shuffle(nodes)

    # flatten and return
    rejoined = [
        x
        for node in nodes
        for x in node
    ]

    return tuple(rejoined)

def rr_accepts_kwargs(pd_code: PDCode, max_crossings: int | None = None, **kwargs):
    """
        Exactly the same as random_relabel_and_reorder but it accepts kwargs without throwing an error.
    """
    return random_relabel_and_reorder(pd_code, max_crossings)

def hamiltonian_mixer(
        pd_code: PDCode, 
        n_steps: int,

        max_crossings: int | float = float("inf"),
        symmetry_type = "Chiral", # conservative assumption

        hamiltonian: Callable[[PDCode, MoveData | None], float] = crossing_hamiltonian, 
        temperature_curve: Callable[[int], float] | None = None,
        end_step: Callable[[PDCode], PDCode] = rr_accepts_kwargs,

        return_full_history: bool = False,
        strict = False,
        **kwargs
    ):
    """
        Takes a planar diagram code and applies `n_steps` random Reidemeister moves to it.

        The current approach uses a simple rejection-sampling approach that
        assumes the diagrams are sampled from a Boltzmann distribution. See the masters
        notes for more details.

        If `max_crossings` specified then the mixer will never go over that amount.

        If `strict` is set to `True` then the code will be checked at each step to make sure
        it's still a valid pd code. This is expensive, so it is recommended to only enable this
        for debugging purposes.
    """

    steps_left = n_steps
    current_code = pd_code

    history = [current_code]

    # set temperature curve to default
    if temperature_curve is None:
        temperature_curve = functools.partial(constant_curve, temperature=1)

    # keep track of which edges even have valid moves
    edge_choices = list(range(len(current_code)))

    while steps_left > 0:
        # pick a random edge
        selected_edge_pos = random.choice(edge_choices)

        # find the valid moves we can do involving this edge
        valid_moves = get_valid_edge_moves(
            pd_code=current_code, 
            edge_pos=selected_edge_pos,
            max_crossings=max_crossings
        )

        if len(valid_moves) == 0:
            # no point choosing this again
            edge_choices.remove(selected_edge_pos)
            continue

        # compute current state
        current_energy = hamiltonian(current_code, move=None)
        current_step = n_steps-steps_left
        temperature = temperature_curve(current_step)

        # pick a random valid move
        selected_move = random.choice(valid_moves)

        # compute probability of acceptance
        selected_energy = hamiltonian(current_code, move=selected_move)

        ratio = math.exp(-(selected_energy-current_energy)/temperature)
        acceptance_prob = min(ratio, 1)

        # do move with calculated probability
        if random.random() <= acceptance_prob:
            if strict:
                old_code = PDCode(current_code)

            current_code = selected_move.transformation_func(current_code)

            steps_left -= 1

            # reset edge choices
            edge_choices = list(range(len(current_code)))

            if return_full_history:
                history.append(current_code)

            assert len(current_code)//EDGES_PER_NODE == selected_move.num_crossings_after_application
        
            # sanity check, if requested
            if strict and not pd_code_is_valid(current_code, verbose=True):
                print("Code before moving:", old_code)
                print("Selected move:", selected_move)
                raise Exception(f"Error found in PD code: {current_code}")

    if return_full_history:
        return current_code, history

    # perform the end step
    current_code = end_step(
        current_code, 
        symmetry_type=symmetry_type
    )

    return current_code

def curriculum_augmenter(
    pd_code: PDCode, 
    symmetry_type,
    training_state: TrainingState,
    learning_schedule: Callable[
        [TrainingState], tuple[int, Literal[0,1], int]
    ],

    strict = False,

    max_crossings: int | float = float("inf"),
    hamiltonian: Callable[[PDCode, MoveData | None], float] = crossing_hamiltonian,
    temperature_curve: Callable[[int], float] | None = None,
    end_step: Callable[[PDCode], PDCode] = rr_accepts_kwargs,
    **kwargs
):
    """
        Takes in a `pd_code`, a `symmetry_type`, a `training_state`,
        and a function for determining the number of augmentations
        of each type to perform.

        `learning_schedule` should be a (potentially non-deterministic)
        function that takes in a :class:`TrainingState` object and returns
        a tuple that is three integers long. The tuple is interpreted as:
        ```
            (
                Number of node swaps to perform (general transpositions),
                Number of symmetry moves to perform (should be 0 or 1),
                Number of Reidemeister moves to perform (using hamiltonian_mixer)
            )
        ```
        The augmentations are then applied to the code in the quantities given by the tuple,
        in the order they occur in the tuple. The final result is returned, and the `end_step`
        is performed (if requested).

        If `strict` is set to `True` then the code will be checked at the end to make sure
        it's still a valid pd code. This is expensive, so it is recommended to only enable this
        for debugging purposes.

        The four other kwargs are actually kwargs of `hamiltonian_mixer`

        NOTE: node swaps are not curently supported. If `node_swaps > 0` then an error is thrown.
    """

    # get the augmentation counts
    (
        node_swaps, 
        sym_move, 
        reidemeister
    ) = learning_schedule(training_state)

    # do node swaps
    if node_swaps > 0:
        # i kind of suspect node swaps are redundant if you have canonical form
        raise NotImplementedError("I haven't gotten around to this yet.")

    # do the symmetry move
    if sym_move:
        pd_code = random_symmetry(pd_code, symmetry_type)

    # do Redemeister moves
    pd_code = hamiltonian_mixer(
        pd_code=pd_code,
        n_steps=reidemeister,
        symmetry_type=symmetry_type,
        hamiltonian=hamiltonian,
        temperature_curve=temperature_curve,
        end_step=end_step,
        max_crossings=max_crossings
    )

    # check code if requested
    if strict and not pd_code_is_valid(pd_code, verbose=True):
        raise Exception("Invalid code:", pd_code)

    return pd_code