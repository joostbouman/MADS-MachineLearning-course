"""The design of your study: a model over the chunks of a Supreme Court opinion, as a
supergraph, one typed stage per operation.

An opinion comes as two streams of the same chunks, each a `Padded` batch (lesson 4.3):
`embed`, one bge vector of 1024 numbers per chunk, and `regex`, the 58 legal patterns of
4.5 per chunk, standardised. The mask of a `Padded` batch is True where a chunk is real
and False where it is padding; every stage that looks across chunks takes it.

The design projects every chunk, optionally lets the chunks attend to each other,
aggregates them to one vector, optionally adds the regex stream beside it, optionally
passes it through a hidden layer, and scores the 13 issue areas.

Every block the search may leave out is a choice in `forward` (`if self.config.regex:`),
and `@option("regex")` on its stage names the axis of the search space that decides it.
The config a trial draws picks the subgraph that is built. `option` and `Design` are in
`vectormesh.design`, the same for every lesson.

The choices of this design:

- `width`: the numbers per chunk after the projection (4.3: 64);
- `attention`: attention over the chunks of an opinion before the aggregation, with
  `heads` heads (4.3's attention head; vectormesh's `Attention` drops 10% of the
  attention weights while it trains). It adds no position vectors, so it does not see
  the order of the chunks (4.2.3). Within a chunk bge already attended; across
  chunks this stage adds parameters the training opinions must train. The mean right
  after it makes the pair a weighted mean of the chunks whose weights depend on the
  other chunks of the opinion; a stage between them (the feed-forward layer of a
  `TransformerBlock`, 4.2) would let the mixed chunks change before they are averaged;
- `aggregate`: the mean of the real chunks (`"mean"`, 4.3), or a mean weighted by a
  learned score per chunk (`"weighted"`): attention with one learned query of `width`
  numbers, the same for every opinion, and the chunks as keys and values; or
  (`"additive"`, Jb's) a score per chunk from a small network, `width` → 16 → tanh → 1,
  a softmax of those scores over the real chunks of the opinion, and the mean of the
  chunk vectors weighted by it;
- `noise`: Gaussian noise on the bge vectors of the real chunks while training, before
  the projection (Jb's, against overfitting): `noise` times the standard deviation of
  the batch's real chunk values times a standard normal, so 0.1 is 10% of a typical
  value; nothing at evaluation, and no parameters;
- `pca_dim`: a fixed PCA at the very front (Jb's): the bge vectors of the real chunks,
  centred and turned onto their first `pca_dim` principal components, fitted once on
  the first 16 chunks of the training opinions and never trained; 0 leaves it out, and
  1024 keeps every component (a rotation, the control);
- `chunk_dropout`: right after the projection, while training, a share of the numbers of
  every chunk vector is zeroed (and the rest scaled up), as paul1997dijk's
  chipper-caterpillar-68 does; nothing at evaluation, and no parameters;
- `regex`: the legal patterns as a second stream, their masked mean concatenated beside
  the opinion's vector (4.5);
- `dense`: a head of `depth` hidden layers of `head_width` numbers, each with GELU and
  `dropout`, before the classifier; without it the model is linear after the
  projection, up to the attention;
- `skip`: a global skip over the whole head (Jb's idea from lesson 3): the features
  that go into the head are concatenated beside what comes out of its last layer, so
  the classifier sees both. One skip over all layers, not one per layer. Without
  `dense` there is no head to skip, and `skip` changes nothing.

Read it in atlas before you train anything: the shape on every arrow, and where a choice
leaves a stage out.

    atlas-code-nightly view notebooks/4_language/exercises

Run it from the root of the course repository to build every combination of the options
and see the shape after every stage:

    uv run notebooks/4_language/exercises/designs.py

To design your own:

1. Add a stage: a method of `Opinion` whose signature says the shape it takes and the
   shape it gives, under `@jaxtyped(typechecker=beartype)`. Build its layers in
   `__init__`, only when the config chooses it.
2. If the search may leave it out, mark it `@option("<axis>")`, give `Config` a field
   `<axis>: bool = False`, and call it in `forward` under `if self.config.<axis>:`.
3. Add the axis to `SPACE` in `study.py`: `"<axis>": Choice([False, True])`.
"""

from dataclasses import dataclass
from functools import cache
from typing import Literal

import torch
from beartype import beartype
from jaxtyping import Bool, Float, jaxtyped
from torch import Tensor, nn
from vectormesh.components import (
    Attention,
    AttentionAggregator,
    Dense,
    MaskedMeanAggregator,
    Projection,
    Serial,
)
from vectormesh.design import Design, option
from vectormesh.types import Padded


@cache
def principal_axes(components: int, chunks: int = 16) -> tuple[Tensor, Tensor]:
    """The mean bge chunk vector and its first `components` principal axes, as a
    (1024,) and a (1024, components) tensor, fitted on the first `chunks` chunks of
    every training opinion (the carve of 4.3), so no validation opinion is seen."""
    import harness  # here, so the shape check of this file needs no data

    train, _ = harness.parts()
    x = torch.cat([m[:chunks] for m in train.streams["embed"]]).double()
    mean = x.mean(0)
    centred = x - mean
    covariance = centred.T @ centred / (len(x) - 1)
    variances, axes = torch.linalg.eigh(covariance)  # ascending
    order = variances.argsort(descending=True)[:components]
    return mean.float(), axes[:, order].float()


class AdditivePooling(nn.Module):
    """Attention pooling with a scoring network: per chunk `width` → `hidden` → tanh →
    1 score, a softmax over the real chunks of each opinion, and the weighted mean of
    the chunk vectors. Padding gets weight 0; an opinion that is all padding is
    weighted over all its chunks."""

    def __init__(self, width: int, hidden: int = 16) -> None:
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(width, hidden), nn.Tanh(), nn.Linear(hidden, 1)
        )

    def forward(self, padded: Padded) -> Tensor:
        chunks, mask = padded.values, padded.mask
        scores = self.score(chunks).squeeze(-1)  # (batch, chunks)
        keep = mask | ~mask.any(dim=1, keepdim=True)
        weights = torch.softmax(scores.masked_fill(~keep, float("-inf")), dim=1)
        return (chunks * weights.unsqueeze(-1)).sum(dim=1)


@dataclass(frozen=True)
class Config:
    """The choices of the design. The search space draws them (`SPACE` in `study.py`);
    a field the space leaves out keeps its default here."""

    width: int = 64  # numbers per chunk after the projection
    heads: int = 4  # heads of the attention over chunks; `width` must divide by it
    aggregate: Literal["mean", "weighted", "additive"] = "mean"
    dropout: float = 0.0  # in the hidden layers of `dense`
    head_width: int = 64  # numbers per hidden layer of `dense`
    depth: int = 1  # hidden layers in `dense`
    noise: float = 0.0  # relative strength of the training noise on the chunks
    pca_dim: int = 0  # principal components kept at the front; 0 is no PCA
    chunk_dropout: float = 0.0  # on every chunk vector, right after the projection
    attention: bool = False
    regex: bool = False
    dense: bool = False
    skip: bool = False


class Opinion(nn.Module):
    """An opinion's two streams in, a score per issue area out. Each stage is a method
    whose signature states the shape it takes and the shape it gives, in the widths this
    model was built with, and `@jaxtyped` checks that statement on every call."""

    mixing: Attention
    hidden_layers: Serial

    def __init__(
        self, config: Config, dim: int, n_patterns: int, n_classes: int
    ) -> None:
        super().__init__()
        if config.width < 1:
            raise ValueError(
                "Opinion: width must be at least 1; the masked mean with one linear "
                "layer and no projection is the baseline, which study.py measures by "
                "itself"
            )
        if config.dense and (config.depth < 1 or config.head_width < 1):
            raise ValueError(
                "Opinion: a head of `dense` needs depth and head_width of at least 1"
            )
        if config.attention and config.width % config.heads:
            raise ValueError(
                f"Opinion: width {config.width} does not split over {config.heads} "
                "heads; pick a width that divides by heads"
            )
        self.config = config
        self.dim, self.n_patterns, self.n_classes = dim, n_patterns, n_classes
        self.width = config.width
        self.d_in = config.pca_dim or dim
        if config.pca_dim:
            if not 1 <= config.pca_dim <= dim:
                raise ValueError(f"Opinion: pca_dim is 0 or from 1 to {dim}")
            mean, axes = principal_axes(config.pca_dim)
            # buffers, not parameters: the PCA is fixed and n_params leaves it out
            self.register_buffer("pca_mean", mean)
            self.register_buffer("pca_axes", axes)
        self.projection = Projection(self.d_in, config.width)
        self.chunk_drop = nn.Dropout(config.chunk_dropout)
        # an optional stage's layers exist only in the subgraph that uses them, so
        # n_params counts what the trial trained
        if config.attention:
            self.mixing = Attention(config.width, num_heads=config.heads)
        if config.aggregate == "weighted":
            self.pooling = AttentionAggregator(config.width)
        elif config.aggregate == "additive":
            self.pooling = AdditivePooling(config.width)
        else:
            self.pooling = MaskedMeanAggregator()
        self.mean = MaskedMeanAggregator()
        self.d_fused = config.width + (n_patterns if config.regex else 0)
        self.head_width = config.head_width
        if config.dense:
            sizes = [self.d_fused] + [config.head_width] * config.depth
            self.hidden_layers = Serial(
                [
                    Dense(n_in, n_out, dropout=config.dropout)
                    for n_in, n_out in zip(sizes, sizes[1:])
                ]
            )
        self.d_skip = self.d_fused + config.head_width
        if not config.dense:
            self.d_head = self.d_fused
        elif config.skip:
            self.d_head = self.d_skip
        else:
            self.d_head = config.head_width
        self.classifier = Projection(self.d_head, n_classes)

    @jaxtyped(typechecker=beartype)
    def pca(
        self,
        chunks: Float[Tensor, "batch chunks {self.dim}"],
        mask: Bool[Tensor, "batch chunks"],
    ) -> Float[Tensor, "batch chunks {self.d_in}"]:
        # padding stays zero, so it looks like padding to every later stage
        turned = (chunks - self.pca_mean) @ self.pca_axes
        return turned * mask.unsqueeze(-1)

    @jaxtyped(typechecker=beartype)
    def jitter(
        self,
        chunks: Float[Tensor, "batch chunks {self.d_in}"],
        mask: Bool[Tensor, "batch chunks"],
    ) -> Float[Tensor, "batch chunks {self.d_in}"]:
        # only while training: noise relative to the size of the real chunk values
        if not self.training or self.config.noise <= 0 or not mask.any():
            return chunks
        scale = chunks[mask].std().detach()
        noise = torch.randn_like(chunks) * mask.unsqueeze(-1)
        return chunks + self.config.noise * scale * noise

    @jaxtyped(typechecker=beartype)
    def project(
        self, chunks: Float[Tensor, "batch chunks {self.d_in}"]
    ) -> Float[Tensor, "batch chunks {self.width}"]:
        return self.projection(chunks)

    @jaxtyped(typechecker=beartype)
    def drop(
        self, chunks: Float[Tensor, "batch chunks {self.width}"]
    ) -> Float[Tensor, "batch chunks {self.width}"]:
        # zeroes a `chunk_dropout` share of every chunk's numbers, only while training
        return self.chunk_drop(chunks)

    @option("attention")
    @jaxtyped(typechecker=beartype)
    def attend(
        self,
        chunks: Float[Tensor, "batch chunks {self.width}"],
        mask: Bool[Tensor, "batch chunks"],
    ) -> Float[Tensor, "batch chunks {self.width}"]:
        return self.mixing(Padded(chunks, mask)).values  # padding is never attended to

    @jaxtyped(typechecker=beartype)
    def aggregate(
        self,
        chunks: Float[Tensor, "batch chunks {self.width}"],
        mask: Bool[Tensor, "batch chunks"],
    ) -> Float[Tensor, "batch {self.width}"]:
        return self.pooling(Padded(chunks, mask))

    @option("regex")
    @jaxtyped(typechecker=beartype)
    def patterns(
        self,
        regex: Float[Tensor, "batch chunks {self.n_patterns}"],
        mask: Bool[Tensor, "batch chunks"],
    ) -> Float[Tensor, "batch {self.n_patterns}"]:
        return self.mean(Padded(regex, mask))  # the standardised share per pattern

    @jaxtyped(typechecker=beartype)
    def fuse(
        self,
        opinion: Float[Tensor, "batch {self.width}"],
        shares: Float[Tensor, "batch {self.n_patterns}"],
    ) -> Float[Tensor, "batch {self.d_fused}"]:
        return torch.cat([opinion, shares], dim=-1)

    @option("dense")
    @jaxtyped(typechecker=beartype)
    def hidden(
        self, features: Float[Tensor, "batch {self.d_fused}"]
    ) -> Float[Tensor, "batch {self.head_width}"]:
        return self.hidden_layers(features)

    @option("skip")
    @jaxtyped(typechecker=beartype)
    def shortcut(
        self,
        before: Float[Tensor, "batch {self.d_fused}"],
        after: Float[Tensor, "batch {self.head_width}"],
    ) -> Float[Tensor, "batch {self.d_skip}"]:
        # one skip over the whole head: what went in, beside what came out
        return torch.cat([before, after], dim=-1)

    @jaxtyped(typechecker=beartype)
    def classify(
        self, features: Float[Tensor, "batch {self.d_head}"]
    ) -> Float[Tensor, "batch {self.n_classes}"]:
        return self.classifier(features)

    @jaxtyped(typechecker=beartype)
    def forward(
        self, streams: tuple[Padded, Padded]
    ) -> Float[Tensor, "batch {self.n_classes}"]:
        embed, regex = streams
        chunks = embed.values
        if self.config.pca_dim:
            chunks = self.pca(chunks, embed.mask)
        chunks = self.drop(self.project(self.jitter(chunks, embed.mask)))
        if self.config.attention:
            chunks = self.attend(chunks, embed.mask)
        features = self.aggregate(chunks, embed.mask)
        if self.config.regex:
            features = self.fuse(features, self.patterns(regex.values, regex.mask))
        if self.config.dense:
            head = self.hidden(features)
            if self.config.skip:
                features = self.shortcut(features, head)
            else:
                features = head
        return self.classify(features)


# The model and the config that switches its options, as the study reads them.
DESIGN = Design(Opinion, Config)


if __name__ == "__main__":
    # Two opinions of 5 chunks, the second with 2 chunks of padding, as the loader gives
    # them: enough to trace every shape.
    mask = torch.tensor([[True] * 5, [True] * 3 + [False] * 2])
    streams = (
        Padded(torch.randn(2, 5, 1024), mask),
        Padded(torch.randn(2, 5, 58), mask),
    )
    DESIGN.show(streams, dim=1024, n_patterns=58, n_classes=13)
