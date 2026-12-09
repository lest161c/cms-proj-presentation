META, do not read aloud. This file is the TTS master for the talk script.
Target about 30 minutes, main deck, slides one to thirty one. Each block starts
with a header line that begins with HASH symbols; strip those lines before
synthesis. Backup slides 32 to 49 are question and answer material, not part
of this recording. The table at the very end is not for speech.

(SPEC 0073, 2026-11-19: a candidate-set slide was inserted as slide ten, so
the former slides ten to thirty are now eleven to thirty one and the backup
pages shifted accordingly. The slide_XX wav files under tts/ predate this
insertion and need a re-render.)

## SLIDE 1 — Title

This project started with two questions that sound simple and are not.
First, sparse attention is supposed to make transformers tractable at scale.
But in cell tracking, does removing structure cost accuracy, and where does
sparsity actually pay? The field's default answer is sparsify and hope. We
turned that into a measurement study, and the answer is regime dependent in
a way that kernel benchmarks completely hide. Second, what carries the
association signal between frames, and how much of it can we train without
tracking labels? The answer there is mostly position, and what remains over
position is exactly what our encoder adds. The answers are uncomfortable in
both directions, and that is what the next half hour is about.

## SLIDE 2 — Agenda

Part one is the attention study. Four architectures defined against the
Trackastra baseline, an ablation that removes the structural prior, and four
comparison regimes. Isolated kernels, full model at batch sixty four, real
sequences, and training. Part two is the signal study. A leak free probe, a
from scratch encoder, Achard's injection protocol as the fair comparison
harness, and the proposal's pretext, which failed for a reason we could
diagnose down to the loss geometry, with a fix that works, and a decision
not to scale it.

## SLIDE 3 — Part I divider

Part one.

## SLIDE 4 — CachedDistAttention

Before the architectures, the discovery that motivated them. When we
profiled the baseline, the attention kernels themselves were not the
problem. What the profile showed is that the spatial distance tensor is
recomputed identically in every one of the transformer layers. Same
coordinates in, same distances out, layer after layer, plus a fresh mask
materialization each time. That is pure redundancy, and no amount of kernel
engineering touches it, because it lives on the caller side, in the tensor
construction, not in the arithmetic. CachedDistAttention is the minimal
response. Build the distances once per forward pass and share them across
all layers. The outputs are bit identical to the baseline, so semantics are
provably unchanged. The single layer forward gains are one point seven six
at two hundred fifty six tokens, decaying to one point two six at two
thousand forty eight. Real, but misleading if you stop there. Attention is
a minority of the training step, so the epoch level translation is bounded
by Amdahl's law at about four percent, and we measured three percent. I
keep this architecture in the talk for the methodological point, not the
speed. Profile for redundancy before you architect for speed. Here, the
discovery was worth more than the cache.

## SLIDE 5 — SparseMask

SparseMask attacks the other half of the caller side cost. The baseline
materializes the full token by token mask. SparseMask builds a K nearest
neighbour mask by scatter, which costs order N times K writes instead of
order N squared, and then runs exactly one masked attention call on the
vendor's flash path, at native tensor shape. Native shape matters more than
it sounds. Keeping queries, keys and values where the fused backend expects
them is why this runs on the fast path at all. No gather, no copies, no
custom kernel. Two departures from the baseline are deliberate, and both
were ablated. The mask keeps exactly K entries per row instead of all pairs
within the cutoff distance, and it drops the baseline's decay weighting. The
structural restriction is the only prior left, which is what makes the later
ablation interpretable. There is also a FlexAttention sibling of this design
worth remembering. It runs flat at about zero point two two milliseconds
with linear memory, and it is the fastest mask capable path at large token
counts. Park that until the memory cliff slide.

## SLIDE 6 — SparseGather

SparseGather goes one step further and asks, why build any token by token
object at all. Gather the K neighbours' keys and values into a compact
tensor, and run attention as many independent one by K problems. Compute
and memory are linear in the neighbour budget. This is the only design whose
cost is a function of K rather than of N. The price is visibility. The
selected keys and values are physically copied out of the flash path, and
below about one thousand tokens you are launch bound. Every K from two to
sixty four sits on the same plateau of roughly zero point three
milliseconds, because the copy and the kernel launch dominate, not the
arithmetic. Past that, time scales with N times K, exactly as theory says.
We also measured two alternative gather backends, a fused and a matmul based
variant. They stay within forty three percent of this path across all token
counts. So backend choice here is a constant factor. The structural
decision is the gather itself.

## SLIDE 7 — DenseFlash

DenseFlash is the control condition, and I present it as one. Remove the
mask, remove the bias, plain flash attention, linear memory. The token by
token object never exists. The point of this architecture is not that it is
fast, although it is. The point is that it isolates the one variable the
whole study is about, the structural prior. If the cutoff is merely a speed
knob, DenseFlash dominates everywhere for free. If the cutoff carries
signal, DenseFlash shows the bill. Both happen, and the next two slides are
the receipts.

## SLIDE 8 — Cutoff ablation

The ablation ran as a leave one condition out campaign. Five hundred epochs,
epoch matched, six conditions, and every fold and seed cell was evaluated on
its held out condition. Removing the cutoff is worse in twelve out of twelve
fold and seed cells. Pooled, that is plus forty seven point five on the
tracking error metric, with a ninety five percent confidence interval from
thirty two to sixty two. Three things make this strong evidence and not an
anecdote. The leave one condition out design means every test is on a
condition the model never saw. The paired analysis means the sign is
consistent in every single cell, so the mean is not driven by an outlier.
And the confidence interval excludes zero comfortably. Direction was already
visible at one hundred epochs, and the five hundred epoch rerun confirmed it
at matched budget. Conclusion. The cutoff is not a speed knob we pay accuracy
for. It is load bearing. That reframes the design space. The interesting
architectures are not remove structure for speed, but keep the information
and change the cost structure.

## SLIDE 9 — What the cutoff buys

The tracking error metric is a composite, and the decomposition tells you
what the cutoff actually does. The effect splits into association errors,
which are link quality, and division errors. The association term carries
the effect, plus thirty two. Track continuity improves with it. The division
term does not move. That has a mechanical explanation. Divisions are decided
by a downstream rule that consumes the association scores but applies its
own logic. Restricting the candidate set changes which links are available,
not how a division is scored. So when you attribute the plus forty seven
point five, attribute it to matching, not to reproduction events. And take
the general warning. In tracking, single number comparisons hide which
component responded. Whenever you see a tracking error delta, ask which term
moved.

## SLIDE 10 — The other methods we tried

Before the rankings, the rest of the candidate set. FlexAttention is
PyTorch's compiled block sparse attention. It expresses the cutoff mask as
a block mask and keeps memory linear, and it runs in every comparison that
follows as the memory safe masked variant. Then the ones that fell out.
NSA, native sparse attention, is hardware aligned dynamic sparsity,
compression plus block selection. At cell tracking sequence lengths its
overhead dominates, eleven point seven times slower than the baseline at
small N, so it is rejected. The MiniMax block sparse kernel is an external
reference implementation, off the speed memory frontier at every sequence
length, so it stays a reference, not a candidate. Token reordering, sorting
tokens by spatial proximity the way Point Transformer V3 serializes point
clouds, changes nothing, ninety nine to one hundred two percent of baseline
time on real centroids, so it is not adopted. And neighborhood attention,
fixed local windows from prior work, we did not benchmark, because the K
nearest neighbour variants already cover the same locality prior. That is
the full set. Four architectures, FlexAttention, and the outside options.

## SLIDE 11 — Fastest kernel flips with N

The kernel benchmark at batch sixty four, and the honest headline is that
the fastest kernel flips with the sequence length. That means any
context free fastest attention claim is noise. The readings that do not fit
on the slide. First, SparseMask is insensitive to K. Time spread is under
two percent from K equals two to K equals one hundred twenty eight, because
the attention call dominates, not the mask volume. Cutting K buys nothing.
Second, adding the baseline's relative position bias costs plus or minus one
point five percent. The learned prior is essentially free once the structure
is sparse. Third, SparseGather's three backends, the standard one, a fused
variant, and a matmul based variant, stay within forty three percent of each
other across all token counts. Backend choice is a constant factor, not a
design axis. And at the top end, FlexAttention runs flat at about zero point
two two milliseconds with linear memory. The masked path that never becomes
the bottleneck. The meta lesson. Report the sequence length and the batch
size, or the number is meaningless.

## SLIDE 12 — Memory is the cliff

The same grid, but memory. Here the ranking inverts, which is why memory
gets its own slide. Time differences across architectures are second order.
Memory is binary. Dense masked at batch sixty four does not get slower at
eight thousand tokens. It stops. The allocation fails. The sparse paths stay
flat. The detail sweep puts numbers on the knob. At eight thousand tokens,
SparseGather spans forty five to seven hundred fifty one megabytes from K
equals two to K equals sixty four. Context buys linearly with K. And
DenseFlash survives everywhere, because flash attention never materializes
the score matrix. It is the only dense option that scales at all. The
reframing I want you to take away. At training scale, the token by token
mask looked like overhead. At inference scale, it is the thing that ends the
experiment. Overhead and feasibility are the same object at different
sequence lengths.

## SLIDE 13 — Mask cost is caller side

The engineering insight I would rank highest from part one. After the
distance cache, the remaining cost is the mask materialization, about four
point four milliseconds per call. And caching cannot touch it, because the
mask depends on the nearest neighbour result, which changes with every layer
input. This is a taxonomy lesson. Caller side cost, meaning data dependent
tensor construction, and kernel side cost, meaning arithmetic on existing
tensors, respond to completely different optimizations. The cache removed a
redundant computation. Scatter replaces an expensive construction with a
cheap one. Kernel tuning does neither. Every optimization proposal should
first declare which of the two it attacks. That taxonomy is why the
architecture list looks the way it does. Each design attacks a different
caller side term.

## SLIDE 14 — K equals sixteen

One flag before the numbers, so it does not derail the discussion later.
Held out looks better than in sample in this table. That is not
generalization running backwards. The two columns do not average the same
thing. In sample is the mean over five conditions whose difficulty spans
five to seven hundred five AOGM errors, and trpL alone is among the easiest
conditions in the dataset. The columns differ by condition difficulty, not
by information. The honest generalization test is the paired bootstrap
inside trpL, configurations trained with and without trpL, evaluated on the
same sequences, and that is where every penalty number I quote comes from.
The neighbour budget. The negative result first. K equals eight matches the
baseline in sample but fails on the held out trpL condition, a real
degradation, not noise. Above eight, the evidence splits, and no sparse K
dominates. Sixteen is the best sparse setting in sample, two hundred one
point eight against two hundred four point nine for thirty two, and on the
six condition ranking, one seventy six point seven against one seventy
eight. Thirty two is the best held out setting, forty three point nine
against fifty one point zero, but that gap is inside the seed spread and
rests on a single held out condition. The bootstrap agrees with the split.
Sixteen pays a real held out penalty, its interval excludes zero. Thirty
two's interval includes zero. The tempting trade, cutting K for speed, is
closed by the K insensitivity result. SparseMask time is flat in K, so
halving K saves nothing, and doubling K doubles the gather memory. So this
is a priority decision, not a measurement outcome. The report's default is
sixteen, the smallest safe count, with thirty two as the accuracy first
alternative. Three seeds, trpL held out, and on the twelve held out DeepCell
test videos every sparse K matches the baseline within seed variance. The
full sweep from K equals two to one hundred twenty eight is on the backup
slides.

## SLIDE 15 — Full model at batch sixty four, four thousand tokens

Full model inference. And full model is doing work in that sentence.
Production token construction, linker included, not isolated layers with
synthetic tensors. The sparse advantage grows with the sequence length.
FlexAttention and SparseMask run below the dense baselines at every
measured length, tied with each other at five hundred twelve, and the gap
widens from there. SparseGather sits above the dense baseline until two
thousand forty eight, the per token gather copies only pay once the
quadratic cost dominates. At four thousand ninety six the lead is three x
on the forward pass and two x on the total, and the dense baselines end at
that length, they do not run at eight thousand. Keeping the cutoff accuracy
that DenseFlash loses, that conjunction, speed and the structural prior
together, is what makes this the first genuine end to end win for sparse
attention in this project. Everything before this sequence length was a
promise. From here, it is a measurement.

## SLIDE 16 — Eight thousand tokens

At eight thousand tokens the statement changes category. Dense does not get
slower. It fails. The allocation is the end of the experiment. All three
sparse variants fit, but their memory bills differ hugely, and that decides
the default. FlexAttention runs the full model in about fifty gigabytes,
the lowest of the set. SparseGather needs fifty seven. SparseMask squeezes
in at eighty six, just under the ninety four gigabyte ceiling. So the
memory safe large N default is FlexAttention. Beyond a few thousand objects
per window, the dense route is not an option, and every design decision
should be made knowing that. The earlier you accept that the token by token
object is the failure point, the less infrastructure you build around a
route that cannot scale.

## SLIDE 17 — Real sequences

The reality check, and the slide that redirected the optimization effort.
Real vanvliet sequences, full pipeline. Prediction dominates at sixty one
percent of wall time, the greedy linker is fourteen percent, and attention
lives inside the prediction share, not as a line item of its own. Two
consequences. First, every kernel level difference from part one compresses
into single digit percent of the real wall. The ranking survives. The
magnitude does not. Second, the actual cost drivers sit around attention.
Feature extraction, token construction, and the linker's post processing.
This is why real sequences are their own comparison regime, and why I would
not sign off on an optimization plan based on isolated attention timing
alone. We measured the pipeline we ship, not the kernel we benchmarked.

## SLIDE 18 — Training

Training, and the answer to the question, does sparse attention speed up
training, is no. Attention is not the bottleneck, and the profile proves it.
The step wall decomposes as follows. Normalization chain, thirty nine
percent. Attention kernels, twelve percent. Other GPU kernels, thirty five
percent. Host side, fifteen percent. The normalization chain is the story,
and it is worth ninety seconds of mechanism. The blockwise causal
normalization needs the number of blocks, a GPU scalar, as a tensor shape,
and it boolean masks timepoints before indexing. Both force a device
synchronization. Five syncs per call, forty eight calls per step. Two hundred
forty forced synchronizations, and between them the GPU idles. The thirty
five percent other kernels bucket is the symptom of the same disease.
Thousands of tiny elementwise and indexing launches around matrix
multiplications that are far too small to fill an H100. Elementwise work
alone is seventeen point seven percent of the wall. The fix is an objective
level change. A synchronization free, batched normalization. Attention
arithmetic is twelve percent of the wall. Even making it free moves the step
by twelve percent, and a realistic two x win moves it six percent. That is
the Amdahl statement, and it is why part one's speed results are inference
results. And to be clear, training mode itself was benchmarked separately.
The backward pass stays flash class for every sparse variant, so no
quadratic cost hides in training. The one place training differs from
inference is gather memory, where the autograd graph retains the gathered
tensors and the training forward OOMs at thirty two k. That detail is on the
backup slides. One honesty note. The profiler inflates host side spans by
about twenty percent. The ordering and the mechanism are robust. The
absolute host numbers are upper bounds.

## SLIDE 19 — Recommendation

The ladder, keyed by regime. Because the data says no global winner exists,
and pretending otherwise is how wrong infrastructure gets built. Training.
The architecture is chosen at training time but pays off at inference, so
training speed is the wrong criterion. Any attention swap costs two point
nine percent of the epoch, inside the six percent seed spread. Keep the
cutoff, forty seven AOGM errors without it, and trade that minimal cost for
an architecture that stays low memory and fast at high N later. The
normalization chain is where training wall time actually goes, that is a
separate optimization target. Batch sixty four up to two thousand forty
eight tokens. Dense baseline. Nothing beats it. Four thousand ninety six to
eight thousand tokens. SparseMask. Twice as fast at four thousand, accuracy
kept, and dense stops running at the top. Sixteen thousand tokens and
beyond. FlexAttention for memory safety, SparseGather for speed with a real
memory bill. Universal rule. Real sequences before kernel ladders. That is
part one.

## SLIDE 20 — Part II divider

Part two. What carries the association signal, and how far can we get
without tracking labels.

## SLIDE 21 — The probe

Part two needed an instrument before it needed results, because the
question, what carries the signal, is exactly the kind of question where a
sloppy measurement gives you the answer you built in. The probe's
construction is the science. Candidates are the K equals eight nearest cells
in the next frame, chosen by centroid distance only. Coordinates first.
Features never see the shortlist. That ordering is the leak freedom
argument. If features could select their own candidates, high accuracy would
be self fulfilling. The construction covers ninety nine point three percent
of true matches, so the ceiling loss from candidate selection is under one
percent. The scorer is a shared two layer multilayer perceptron over
anchor candidate pairs, with softmax over the K candidates, and a linear
scorer as control. And there are two protocols by design. Frame cross
validation, which measures within condition discrimination. And leave one
condition out, which measures transfer to an unseen condition. Every number
on the next slide means something different depending on which protocol
produced it.

## SLIDE 22 — Probe table

Three moves through the table. Move one, within condition. Handcrafted
geometry wins frame cross validation, so inside a known condition, explicit
position and shape features are strong, and no learned embedding needs to
beat them. Move two, transfer. Leave one condition out reverses the
ranking. Our ScaledCNN leads at zero point eight two six, while the
handcrafted features fall below their frame cross validation values. That is
the transferable signal result. Learned image features generalize across
conditions better than handcrafted ones, from one point four seven million
parameters. Move three, the calibration rows. DINOv2 trails at zero point
six four. Foundation features are tuned for semantics, not for these cells,
and scale does not buy signal here. The N T Xent encoder fails outright at
zero point five six. That is the July encoder, and its failure built the
next two slides. And the row that keeps us honest. Nearest centroid alone
reaches zero point eight one one in the transfer protocol. Our margin over
explicit geometry is zero point zero one five. Position carries most of the
within experiment signal. The learned features' entire measurable value is
the cross condition transfer margin. Anyone who quotes the zero point eight
two six without the zero point eight one one is selling.

## SLIDE 23 — Pretext design

Why time aware pairs for the encoder's pretext. And I want to give the
alternatives their due, because they are not strawmen. DynaCLR ships three
samplers. Classical, two augmented views of one cell at one time point.
Cell aware, same cell, same frame, tracking derived. And time aware. AsCent
learns patch invariance with local neighborhood context. And DynaCLR's own
ablation shows classical roughly ties time aware on linear probe F one score.
So we cannot, and should not, claim the alternatives fail. The argument we
used is task alignment. At inference, the head's job is this. Given an
anchor at time t, decide which cell at t plus one is the same object.
Classical and cell aware pairs never pose that question. Both views come
from the same time point, so the pretext never requires distinguishing same
object later from different object now. Time aware pairs pose exactly it.
And DynaCLR's own framing agrees. Their time aware sampling is the time
arrow prior, moved from pixel space into embedding space. Same object later,
versus different object now. That is the discrimination the comparator
needs. So that is the discrimination the pretext trains.

## SLIDE 24 — Encoder training

The encoder chain. Fail, fix, deliver. And the July attempt matters because
its failure modes dictated every design choice that followed. July, in
detail. Classical sampling, two views of one frame, the second view cropped
at coordinate warped positions, pixels untouched. N T Xent applied directly
to the one hundred twenty eight dimensional output, no projection head,
temperature zero point zero five hard coded, negatives restricted to the
same frame, and vanvliet data only. It did not collapse. It plateaued. And
under equal pretraining exposure it lost to the DynaCLR recipe. The picked
design fixes each flaw deliberately. The DynaCLR N T Xent variant at
temperature zero point three, time aware C T C pairs, batch normalization
after every convolution, the original stack had no normalization layer at
all, and data extended with the DeepCell train and validation splits. Equal
exposure, recipe swap only. The in domain probe moves from zero point seven
three to zero point nine two, and the downstream race from zero point six
seven to zero point eight four. That is the cleanest attribution we have.
Same frames, same positives, different objective. Delivery is frozen, at one
point four seven million parameters. And frozen is a measured decision, not
a preference. Fine tuning peaks at epoch eight and then catastrophically
forgets the self supervised features, and the injection protocol needs fixed
features anyway. And the external check. On DeepCell test frames the encoder
never saw, the July encoder's edge F one score is zero point five eight.
Ours is zero point nine two. Zero shot DINOv2, zero point eight six. With
the exposure caveat that ours saw the DeepCell training and validation
splits during self supervision, and July did not. The fair claim is
generalization to unseen sequences, plus dominance over the July recipe.

## SLIDE 25 — Injection protocol

Injection follows Achard's protocol exactly. And adopting it was the
decision that makes our numbers comparable to anything. The mechanism, from
his thesis and the fork's code. Any backbone registers through the feature
extractor interface and produces per cell features. A projection head, a
linear layer plus layer normalization, applied to the pretrained features
only, reduces them to one hundred twenty eight dimensions. The token then
concatenates the projected features, positionally encoded coordinates, and
layer normalized shallow features, and an input projection maps the
concatenation to the model dimension. Training touches everything except
the frozen backbone. The projection head and the association head learn
from annotated pairs, with binary cross entropy on the elementwise sigmoid.
The parental softmax was dropped because it conflicts with dropout. Feature
augmentation is offline by design. Recomputing a heavy extractor
mid training is the expensive path, so features are precomputed once per
augmented copy, rotated, flipped, and downscaled, and an online rotation
based disambiguation handles the rest. What the protocol buys. Every
backbone, ours, DINOv2, and SAM two point one, runs under identical crops,
identical splits, and identical seeds. That is what makes the next slide a
fair comparison rather than a demonstration.

## SLIDE 26 — Injection result

The result. And the headline is the least informative line on the slide.
Competitive with SAM two point one, not state of the art. Unpack it. On the
bacteria data we match SAM two point one on the association term. Scale
context. SAM two point one is an eighty million parameter foundation model.
Ours is one point four seven million, trained from scratch on this domain.
On DeepCell, once the head split is matched to the reference's ninety one to
twenty seven, a split mismatch that used to inflate the gap, we are on par
in the tracking error, nineteen point three five versus nineteen point nine
three, and lower on the association term, five point seven four versus seven
point four. The residual gap to original Trackastra's total is detection,
not association. And detection is shared infrastructure, not the encoder's
job. Three readings to keep separate. First, the fair reference is SAM two
point one under the same protocol. Original Trackastra trains its features
end to end, which is a different claim. Second, our raw cosine geometry is
not directly discriminative. Same object cosine zero point nine eight seven,
different object zero point nine six eight. Used alone, cosine based greedy
linking over links pathologically. The features become useful after the
projection head and the head training. The raw space is not the product.
Third, this validates the recipe at one point four seven million parameters.
It is not a statement about scale.

## SLIDE 27 — Augmented pairs

The proposal's pretext, and the experiment I would call the most instructive
negative result of the project. The idea is genuinely good on paper. One
segmented frame, a random warp T produces a synthetic next frame, and the
association label is supervision by construction. Cell i maps to its
warped copy, T of i. No tracking annotations. The warp is the supervision
source, not another perturbation. The pilot ran at prototype scale under a
low label protocol. The trpL condition held out, five labeled pairs for
fine tuning, controls, and a pre registered success rule fixed before the
run. Outcome. All arms at fifty percent. Self supervised pretraining, random
initialization, matched control. The rule was not met. The mechanism is
where this becomes more than a failed run. Binary cross entropy over the
token by token association matrix with roughly one in N positives has a
degenerate all negative optimum. The constant predictor sits at the entropy
floor, recorded loss zero point one six zero six, exactly the pool's
positive rate, and it is stationary. Gradient descent has no reason to
leave. Is that just theory? No. We have the stochastic signature. The
control pool escaped once in the recorded run. Reruns of the identical
script and seed collapsed. And on a second pool, binary cross entropy
flipped between days. Escaped once, collapsed the next. Escape is chance,
and chance is not a training schedule. The fix operates at the level the
disease lives in. Per anchor, row wise cross entropy, with exactly one
positive per row. That makes the all negative row maximally lossy, so the
degenerate optimum is non stationary by construction. It learns on both
pools within one hundred steps, with true identity argmax accuracy of one
point zero. Two caveats keep this honest. The warp labels are largely
solvable from coordinates alone. A closed form affine registered matcher
recovers zero point eight six of them. So the supervision is position
dominated regardless of the loss. The pretext could at best teach position.
And transfer is open. No full scale run. Verdict. The objective failed, not
the augmentation family. Per cell contrastive objectives without this
degenerate optimum succeed on microscopy. And we deprioritized rather than
disproved.

## SLIDE 28 — Scorecard

The traceability contract. Every question the proposal asked, with the
answer and the specific measurement that produced it. Nothing on this
scorecard is backed by vibes. Each row points at an artifact. And the
questions we could not answer are not silently dropped. They are on the
limitations slide.

## SLIDE 29 — What next

Priority order, with the reasoning. First, end to end training of the
ScaledCNN under the injection protocol. Frozen was the right first step,
because it isolated the feature quality. But the forgetting result says the
ceiling sits in fine tuning, and that is where competitive with SAM two
point one could become past it. Second, linker ablation. Greedy versus the
assignment variant, and division handling. Fourteen percent of inference
wall time and the entire division behaviour live there, and we have not
touched it. Third, the cutoff and K study on a large N dataset, where the
memory cliff is the regime rather than the edge case. Fourth, seeds and
hyperparameters. Two seeds is the weakest point of the statistical story.

## SLIDE 30 — Limitations

The claim boundary, stated before anyone else states it for me. No large N
accuracy claim. The accuracy checkpoints were trained at roughly fifty to
two hundred objects per window, and the large N study is timing only. No
state of the art claim. Bacteria, eight point eight one versus SAM two
point one's seven point zero zero. DeepCell, nineteen point three five
versus Trackastra's eleven point nine with ground truth detections. No
association head pretraining claim. The encoder is delivered frozen, and the
pretext is deprioritized. No low label gain. All arms at fifty percent. No
significance test. Two seeds, and fold and seed cells share data, so
independence is limited. This slide is the fence around the honest claim
space. Everything outside it is future work, not result.

## SLIDE 31 — Close

Closing the loop on the opening questions. Sparse attention. The cutoff is
load bearing. Every fold gets worse without it. And from about four thousand
tokens it is worth its memory. The token by token object is simultaneously
the accuracy mechanism and the scaling failure point, and no single kernel
wins across regimes. Association signal. Position carries most of the within
condition signal. The ScaledCNN's entire measurable value is the cross
condition transfer margin, at one point four seven million parameters.
Achard's protocol makes frozen features a fair drop in. And the warp pretext
fails for a knowable reason. A degenerate optimum in the loss. With a known
fix that we validated at prototype scale, and chose not to scale. Questions.

## NOT FOR SPEECH — Q and A pointers

Backup slides thirty two to forty nine, and the question and answer cards
in the qa folder, cover the following. Full speed curves and all K values,
slides thirty two and thirty six. Mask and cutoff occupancy, slide thirty
four. Kernel verification, slide thirty five. Full probe table, slide
thirty seven. Full injection table, slide thirty eight. Pretext coordinate
solvability numbers, slide thirty nine. Amdahl accounting, slide forty.
Feature use and cosine controls, slide forty one. Vendor documentation on
masked flash attention, slide forty two. Black box masked backend scaling,
slide forty three. Full model detail, slide forty four. Synthetic stress test,
slide forty five. Discarded candidates, slide forty six. Distance cache
effect, slide forty seven. Pretext derivation, question and answer card s twenty
seven. July encoder failure and held out probe, card s twenty three. Other
GPU kernels breakdown, card s seventeen. DynaCLR and AsCent versus time
aware pretext, card s twenty two.
