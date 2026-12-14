from utilities import try_loading_state, save_state_and_config, try_loading_config, sort_tensor_by_indices, save_tensor_as_csv
from constants_and_types import ConfigObject, TrainingState, BIG_FINITE_NUMBER
from torch_datasets import get_dataset_and_loader
from accelerate import Accelerator
from tqdm.auto import tqdm
import plotly.express as px
import loss_functions
import numpy as np
import model_types
import torch
import random
import wandb

def train(config: ConfigObject):
    """
        The main model training function.
    """

    accelerator = Accelerator(log_with="wandb")

    accelerator.print("Loading data...")

    # set seed for deterministic behaviour
    torch.manual_seed(config.random_seed)
    random.seed(config.random_seed)

    # try loading config
    config = try_loading_config(config)

    ModelType = model_types.MODELS[config.model_type]
    model = ModelType(config)

    dataset, dataloader = get_dataset_and_loader(config, verbose=accelerator.is_local_main_process)

    # Define the loss function
    loss_function = config.loss_fn

    # Define the optimizer and scheduler
    optimizer = config.optimizer(
        model.parameters()
    )

    scheduler = config.scheduler(
        optimizer,
    )

    # set up accelerator
    model, optimizer, dataloader, scheduler, loss_function = accelerator.prepare(
        model, optimizer, dataloader, scheduler, loss_function
    )

    # try loading the state
    try_loading_state(config, accelerator)

    # train the model
    # start a new wandb run to track this script
    accelerator.init_trackers(
        project_name=config.wandb_project,
        config=config.as_wandb_legal_dict(),
        init_kwargs={"wandb": {
            "settings": wandb.Settings(),
            "resume": "allow",
            "id": config.model_name,
        }},
    )


    if accelerator.is_local_main_process:
        wandb_track = accelerator.get_tracker("wandb", unwrap=True)

        # log model gradients
        wandb_track.watch(
            model, 
            loss_function, 
            log_freq=config.logging_frequency, 
            log="parameters"
        )

    last_train_loss = dataloader.dataset.training_state.current_loss

    # training loop
    while True:
        epoch = dataloader.dataset.training_state.epoch

        model.train()  # Set the model to training mode

        total_loss = 0.0
        batch_count = 0

        accelerator.print("Training...")

        # keep track of these in a seperate tensor for non-full batch training
        saved_embeddings = torch.empty((0, config.n_views, config.proj_dim), device=accelerator.device)
        
        # keep track of the true sample order so we can sort them again later.
        # (they're shuffled by the dataloader).
        saved_indices = torch.empty((0, 1), device=accelerator.device)
        
        for views, indices in tqdm(dataloader, disable=not accelerator.is_local_main_process):
            # get rid of the weird extra dimension that gets addded for some reason
            batch_size, _, num_views, __   = views.shape
            
            view_codes       = views.reshape((batch_size, num_views, -1))
            reshaped_indices = indices.reshape((batch_size, -1))

            # zero the gradients
            optimizer.zero_grad()  

            # calculate the embeddings
            views_embedded = model(view_codes)

            # get the loss
            loss = loss_function(views_embedded)

            # do backprop
            accelerator.backward(loss)
            optimizer.step()

            # track stats
            total_loss += accelerator.gather_for_metrics(loss.detach()).mean().item()
            batch_count += 1

            # save embeddings for later
            gathered_embeddings, gathered_indices = accelerator.gather_for_metrics(
                (views_embedded.detach(), reshaped_indices)
            )
            saved_embeddings = torch.cat((saved_embeddings, gathered_embeddings))
            saved_indices = torch.cat((saved_indices, gathered_indices))

        train_loss = total_loss / batch_count

        # put the saved embeddings back in the correct order
        saved_embeddings = sort_tensor_by_indices(saved_embeddings, saved_indices)

        num_knots = len(dataset)

        metrics = {
            "loss": train_loss,
            "current_lr": scheduler.get_last_lr()[0],
            "tensor_shape": saved_embeddings.shape,
        }

        # loss function specific metrics
        if isinstance(loss_function, loss_functions.SimCLRLoss):
            # reshape the saved embeddings into the old format
            true_batch, views, input_length = saved_embeddings.shape
            saved_embeddings = saved_embeddings.reshape(
                (true_batch * views, input_length)
            )

            # calculate number of false negatives
            similarity_matrix = loss_function.calculate_similarities(
                saved_embeddings, saved_embeddings
            )

            similarity_matrix_top_quad = similarity_matrix[:num_knots, :num_knots]
            top_quad_rounded = similarity_matrix_top_quad.round()

            # we subtract of identities and divide by two.
            # this gives the number of non-zero entries above the diagonal.
            collision_count = (top_quad_rounded.sum() - num_knots)/2

            metrics["orthogonal_loss"]  = loss_function.orthogonal_loss(num_knots)
            metrics["constant_fn_loss"] = loss_function.constant_fn_loss(num_knots)
            metrics["collision_count"]  = collision_count

        elif isinstance(loss_function, loss_functions.LeJEPALoss):
            # calculate the mean embedding for each knot, then calculate pairwise distances
            means = torch.mean(saved_embeddings, dim=1)
            distances = torch.cdist(means, means).detach().cpu()

            # get the minimum distance that is off diagonal
            # we add the large identity to make sure the diagonal isn't picked
            min_distance = (
                distances + BIG_FINITE_NUMBER*torch.eye(distances.shape[0])
            ).min()

            metrics["minimum_distance"] = min_distance

            # log the distances between means as a histogram
            off_diagonal_distances = []

            # this line suggested by Claude, 9/12/2026
            off_diagonal_distances = distances[~torch.eye(distances.shape[0], dtype=torch.bool)].tolist()

            metrics["parwise_CoM_distances_histogram"] = wandb.Histogram(
                sequence=off_diagonal_distances,
                num_bins=64
            )

            # next, take each set of views for each knot and compute the diameter of this set
            # then, plot the diameters as a histogram
            diameters = torch.cdist(
                saved_embeddings, saved_embeddings
            ).max(dim=-1).values.max(dim=-1).values.tolist()

            metrics["view_ball_diameter_histogram"] = wandb.Histogram(sequence=diameters)


        if epoch % config.logging_frequency == 0:
            # loss function specific metrics
            if isinstance(loss_function, loss_functions.SimCLRLoss):
                # log the top quadrant
                metrics["similarity_matrix_top_quadrant"] = px.imshow(
                    similarity_matrix_top_quad.tolist(), zmin=0, zmax=1
                )

                # log the rounded matrix
                # rounding tells us "are these more same or more different?"
                metrics["similarity_matrix_top_quadrant_rounded"] = px.imshow(
                    top_quad_rounded.tolist(), zmin=0, zmax=1
                )
            elif isinstance(loss_function, loss_functions.LeJEPALoss):
                metrics["pw_distance_of_embedding_means"] = px.imshow(
                    distances
                )

            # # save embedding pictures so we can make gifs later
            # TODO: fix this

            # # token embeddings
            # tok_emb = model.token_embedding_table.weight.cpu().detach()
            # tok_emb_similarity = loss_function.calculate_similarities(tok_emb, tok_emb)
            # metrics["tok_emb_similarity"] = px.imshow(
            #     tok_emb_similarity[:tok_emb.shape[0], :tok_emb.shape[0]].tolist(), zmin=-1, zmax=1
            # )

            # # position embeddings
            # pos_emb = model.position_embedding.weight.cpu().detach()
            # pos_emb_similarity = loss_function.calculate_similarities(pos_emb, pos_emb)
            # metrics["pos_emb_similarity"] = px.imshow(
            #     pos_emb_similarity[:pos_emb.shape[0], :pos_emb.shape[0]].tolist(), zmin=-1, zmax=1
            # )

        # to show how fast we're plateauing
        if epoch > 1:
            metrics["delta_train_loss"] = train_loss - last_train_loss

        # update the current training state
        dataloader.dataset.set_training_state(TrainingState(
            epoch=epoch+1,
            current_loss=train_loss
        ))
        
        last_train_loss = train_loss

        if accelerator.is_local_main_process:
            accelerator.print(
                f"Epoch {epoch}, Loss {train_loss}"
            )

            # log metrics to wandb
            accelerator.log(metrics)
            
        # always save the model
        accelerator.wait_for_everyone()
        save_state_and_config(config, accelerator)

        if accelerator.is_local_main_process:
            # save the data
            folder = f"{config.PATH}/embedding_saves/"

            save_tensor_as_csv(
                saved_embeddings, folder, 
                filename=f"{config.model_name}_epoch_{epoch}"
            )

        # learning rate scheduling
        scheduler.step(epoch=epoch)

        # potentially quit if we need to
        if config.max_epochs is not None and epoch > config.max_epochs:
            accelerator.end_training()
            break