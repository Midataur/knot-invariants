from constants_and_types import *
import torch

class SimCLRLoss(torch.nn.Module):
    """
        An implementation of the SimCLR loss function from Chen et al (2020).

        Note: the paper calls this NT-Xent (normalised temperature scaled cross-entropy loss).
    """

    def __init__(self, temperature: float):
        super().__init__()

        # save the paramters for later
        self.temperature = temperature

    def calculate_similarities(self, first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        """
            Calculates the normalised dot product similarity matrix.
        """
        # concatenate into one matrix
        combined = torch.cat((first, second))

        # compute normalised dot-product similarity
        row_normalised = torch.nn.functional.normalize(combined) # (2B, E)
        similarities =  row_normalised @ row_normalised.transpose(0, 1) # (2B, 2B)

        return similarities

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """
            Assumes that `embeddings` is tensor of shape `(B, 2, E)`, where
            `B` is the batch-size and `E` is the final embedding dimension.

            The second dimension should be the two different embeddings for each pair.
        """
        # split the views into first and second embeddings
        first  = embeddings[:, 0, :]
        second = embeddings[:, 1, :]

        # compute the logits (the arguments for the exponentials)
        similarities = self.calculate_similarities(first, second)
        logits = similarities/self.temperature # (2B, 2B)

        # set the diagonal to -infty.
        # this has the same effect as the the denominator
        # indicator function in the original paper.
        logits -= torch.zeros(logits.shape, device=logits.device).fill_diagonal_(float("inf"))

        # create a tensor describing where the other thing in the pair is.
        # this acts as the "class label" for cross entropy loss.
        num_rows = first.shape[0]
        index = torch.arange(num_rows, device=logits.device)
        targets = torch.cat((index+num_rows, index))

        # compute the cross entropy loss
        return torch.nn.functional.cross_entropy(logits, targets)
    
    def orthogonal_loss(self, num_knots: int):
        """
            Returns what the loss would be if we had perfect orthogonality.
        """

        return -math.log(
            math.exp(1/self.simclr_temp)/(
                math.exp(1/self.simclr_temp) + 2*(num_knots-1)
            )
        )
    
    def constant_fn_loss(self, num_knots: int):
        """
            Returns what the loss would be if we had learned a constant function.
        """

        return -math.log(
            math.exp(1/self.simclr_temp)/(
                math.exp(1/self.simclr_temp)*(2*num_knots-1)
            )
        )
    
    def __repr__(self):
        return f"loss_functions.SimCLRLoss(temperature={self.temperature})"

class SIGReg(torch.nn.Module):
    """
        Taken directly from https://github.com/galilai-group/lejepa/blob/main/MINIMAL.md.
    """

    def __init__(self, knots=17):
        super().__init__()
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, proj):
        # transpose to match the format they use
        proj = torch.transpose(proj, 0, 1)

        A = torch.randn(proj.size(-1), 256, device=proj.device, dtype=proj.dtype)
        A = A.div_(A.norm(p=2, dim=0))

        x_t = (proj @ A).unsqueeze(-1) * self.t
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        statistic = (err @ self.weights.to(
            device=proj.device, dtype=proj.dtype
        )) * proj.size(-2)

        return statistic.mean()
    
class LeJEPALoss(torch.nn.Module):
    """
        An implementation of the LeJEPA loss.

        0<= lambda <= 1 is a parameter controlling the tradeoff between
        the SIGReg term and the prediction loss term.

        lambda = 0 is entirely prediction.

        lambda = 1 is entirely sigreg loss.

        `knots` passes through to SIGReg. You should be fine to leave it alone.
        I don't know why it's is called that, I didn't pick that name.

        I've also added two custom hyperparameters, `pred_exponent` and `target_radius`.
        The first defines the power that the distance from the center is raised to 
        (setting to 2 recovers the original loss). The second sets a target radius that 
        the embedding balls are aiming for (setting to 1 recovers the original loss). 
        The new term is in my masters notes as "modified LeJEPA loss".
    """

    def __init__(
            self, 
            lambd: float, 

            pred_exponent: float = 2,
            target_radius: float = 1,
            knots: int = 17
        ):
        super().__init__()

        self.lambd = lambd
        self.pred_exponent = pred_exponent
        self.target_radius = target_radius
        self.knots = knots
        self.SIGReg = SIGReg(knots)

    def __repr__(self):
        return f"""loss_functions.LeJEPALoss(
            lambd={self.lambd},
            pred_exponent={self.pred_exponent},
            target_radius={self.target_radius},
            knots={self.knots}
        )"""

    def forward(self, embeddings: torch.Tensor):
        """
            Actually calculates the loss.

            `embeddings` should be a tensor of shape (B, V, d), where:
                * B is the batchsize.
                * V is the number of views (randomised diagrams) per seed diagram.
                * d is the embedding/representation dimension.
        """

        # get dimensions
        B, V, d = embeddings.shape

        # get centers
        centers = embeddings.mean(dim=1) # (B, d)

        # get distance
        centroid_error = embeddings - centers.unsqueeze(1)

        # rescale the distances
        centroid_error = centroid_error/self.target_radius

        # raise to the relevant power and sum
        squared_sum  = centroid_error.pow(self.pred_exponent).sum()

        # compute L_pred
        L_pred = squared_sum/(B*V*d)

        # compute SIGReg loss
        L_sigreg = self.SIGReg(embeddings)

        # return LeJEPA loss
        return (
            self.lambd*L_sigreg +
            (1 - self.lambd)*L_pred
        )

class MinMaxLoss(torch.nn.Module):
    """
        A loss function I'm testing out. It's in my master's notes as
        Min/max discrepancy loss.

        TODO: write a proper docstring if this works.
        TODO: clean up duplicated code. Generally make code better.
    """

    def __init__(self, lambd: float, temperature: float, epsilon = 10**(-2)):
        super().__init__()

        self.lambd = lambd
        self.temperature = temperature
        self.epsilon = epsilon

    def __repr__(self):
        return f"""loss_functions.MinMaxLoss(lambd={self.lambd}, temperature={self.temperature}, epsilon={self.epsilon})"""
    
    def smoothmax(self, tensor: torch.Tensor, dim=0):
        """A smooth approximation of the maximum function"""

        return ((tensor/self.temperature).softmax(dim=dim)*tensor).sum(dim=dim)
    
    def smoothmin(self, tensor: torch.Tensor, dim=0):
        """A smooth approximation of the minimum function"""

        return ((-tensor/self.temperature).softmax(dim=dim)*tensor).sum(dim=dim)

    def forward(self, embeddings: torch.Tensor):
        """
            Actually calculates the loss.

            `embeddings` should be a tensor of shape (B, V, d), where:
                * B is the batchsize.
                * V is the number of views (randomised diagrams) per seed diagram.
                * d is the embedding/representation dimension.
        """

        # get dimensions
        B, V, d = embeddings.shape

        # get centers
        centers = embeddings.mean(dim=1) # (B, d)

        # get distance
        centroid_error = embeddings - centers.unsqueeze(1) # (B, V, d)

        # raise to the relevant power and sum
        squared_sum  = centroid_error.square().sum()

        # compute L_MSE
        L_MSE = squared_sum/(B*V*d)

        # compute the ratio term
        # first, compute the smoothmax radii approximation
        internal_dists = centroid_error.norm(dim=2)
        radii = self.smoothmax(internal_dists, dim=1)

        # compute the numerator
        numerator = 2*self.smoothmax(radii)

        # compute the inter class distances
        distances = torch.cdist(centers, centers)

        # this line suggested by Claude, 9/12/2026
        off_diagonal_distances = distances[~torch.eye(distances.shape[0], dtype=torch.bool)]
        denominator = self.smoothmin(off_diagonal_distances)

        L_ratio = numerator/(denominator + self.epsilon)

        # return the loss
        return (
            self.lambd*L_ratio +
            (1 - self.lambd)*L_MSE
        )

EuclideanDistanceLoss = LeJEPALoss | MinMaxLoss