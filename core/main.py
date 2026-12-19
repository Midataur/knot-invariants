from pd_utils import EDGES_PER_NODE, pd_canonical_form
from constants_and_types import Knot, ConfigObject, TrainingState
import loss_functions as loss_functions
import torch
import functools
import mixer

# define some constants
TRAIN_NO_MORE_THAN = 11 # the maximum number of crossings in the og diagram
MAX_MIX_STEPS      = 16
MAX_CROSSINGS      = 20
MAX_EPOCHS         = 10_000

hamiltonian = mixer.crossing_hamiltonian

def pdcf_with_kwargs(pd_code, **kwargs):
    return pd_canonical_form(pd_code)

def random_sym_then_pdcf(pd_code, symmetry_type):
    return pd_canonical_form(
        mixer.random_symmetry(pd_code, symmetry_type)
    )

def learning_schedule(training_state: TrainingState):
    # do a simple poisson distribution with increasing rate and cap
    # and no random symmetries

    epoch = training_state.epoch

    n_node_swaps = 0
    do_sym       = False

    # determine rate
    # i chose a curve that looked reasonable: https://www.desmos.com/calculator/5mtauxjszq
    rate = (2*MAX_MIX_STEPS*epoch)/MAX_EPOCHS if epoch <= MAX_EPOCHS/2 else MAX_MIX_STEPS

    # add an offset
    rate += 3

    n_reidemeister = torch.poisson(torch.tensor([float(rate)])).item()

    # add an offset

    # cap out at max_mix_steps
    n_reidemeister = min(MAX_MIX_STEPS, n_reidemeister)

    return (
        n_node_swaps,
        do_sym,
        n_reidemeister
    )

mixer_to_use = functools.partial(
    mixer.curriculum_augmenter,

    hamiltonian=hamiltonian,
    end_step=pdcf_with_kwargs,
    max_crossings=MAX_CROSSINGS,
    learning_schedule=learning_schedule
)

# set up the train set decider
def get_train_set(knots: list[Knot]):
    """
        Enforce a maximum crossing count on seeds knots in the training set.
    """

    return list(filter(
        lambda x: len(x.pd_code)//EDGES_PER_NODE <= TRAIN_NO_MORE_THAN,
        knots
    ))

optimiser = functools.partial(
    torch.optim.AdamW,
    lr=3*(10**-4), # learning rate
    weight_decay=0.1
)

scheduler = functools.partial(
    torch.optim.lr_scheduler.CosineAnnealingWarmRestarts,
    T_0=MAX_EPOCHS, # time between restarts
)

loss_function = loss_functions.MinMaxLoss(
    lambd=0.1,
    temperature=0.01
)

# the actual config object i'm using for this run.
# documentation of parameter meanings can be found
# in the custom_types file.

CONFIG = ConfigObject(
    model_name        = "curriculum-minmax-LT11-5",
    model_type        = "BasicTransformer",
    raw_db_filename   = "katlas.rdf",
    data_url          = "http://katlas.org/Data/katlas.rdf.gz",
    dataset_type      = "knotdatawithtransforms",
    wandb_project     = "knot-simclr",
    random_seed       = 42,

    extra_notes       = f"Only training on knots with at most {TRAIN_NO_MORE_THAN} crossings.",

    get_train_set     = get_train_set,
    n_embed           = 200,
    n_heads           = 10,
    dropout           = 0,
    n_blocks          = 4,
    normalize_outputs = False, # make sure this is off if using LeJEPA

    proj_dim          = 20,

    max_crossings     = MAX_CROSSINGS,
    mixer_to_use      = mixer_to_use,

    n_views           = 16,
    loss_fn           = loss_function,
    optimizer         = optimiser,
    scheduler         = scheduler,
    logging_frequency = 100,
    batchsize         = 253,

    max_epochs        = MAX_EPOCHS,
    n_workers         = 6,
    PATH              = "."
)

# sanity check
assert CONFIG.n_embed % CONFIG.n_heads == 0

if __name__ == "__main__":
    print("Loading libraries...")
    from training import train
    train(CONFIG)