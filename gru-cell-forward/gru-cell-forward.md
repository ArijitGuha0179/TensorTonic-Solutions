## The Problem with Vanilla RNNs

A vanilla RNN processes sequences by maintaining a hidden state that gets updated at each time step:

$$
h_t = \tanh(x_t W_{xh} + h_{t-1} W_{hh} + b)
$$

During backpropagation, the gradient passes through a sequence of weight matrices and activation derivatives. When these products shrink, early inputs have little influence on the learning signal. This is the **vanishing gradient** problem.

The GRU (Gated Recurrent Unit) solves this by introducing **gates** that control information flow.

---

## The Core Idea: Gating

A gate is a vector of values between 0 and 1 (produced by a sigmoid). When you multiply a signal by a gate:

- Gate value near 0: block the signal (multiply by ~0)
- Gate value near 1: pass the signal through (multiply by ~1)
- Gate value of 0.5: pass half the signal

Gates let the network learn **when** to update its memory and **when** to preserve it unchanged. This creates shortcuts for gradients to flow backward without shrinking.

---

## GRU Architecture Overview

The GRU has two gates:

1. **Update gate ($z_t$)**: decides how much of the old hidden state to keep vs. replace with new information
2. **Reset gate ($r_t$)**: decides how much of the old hidden state to use when computing the new candidate

And one intermediate value:

3. **Candidate hidden state ($\tilde{h}_t$)**: the proposed new hidden state, computed using the reset gate

The final hidden state is a blend of the old state and the candidate, controlled by the update gate.

---

## Step-by-Step Computation

**Input at time step $t$:**
- $x_t$: input vector (shape: input_size)
- $h_{t-1}$: previous hidden state (shape: hidden_size)

**Step 1: Compute the update gate**

$$
z_t = \sigma(x_t W_z + h_{t-1} U_z + b_z)
$$

- $W_z$ maps input features to hidden features. Its shape is $(D,H)$, so a row with $D$ values produces $H$ values.
- $U_z$: weight matrix for hidden state (shape: hidden_size x hidden_size)
- $b_z$: bias vector (shape: hidden_size)
- $\sigma$: sigmoid function, outputs values in $(0, 1)$

The update gate decides: "How much should I update my hidden state with new information?"

**Step 2: Compute the reset gate**

$$
r_t = \sigma(x_t W_r + h_{t-1} U_r + b_r)
$$

Same structure as the update gate, but with different learned parameters.

The reset gate decides: "How much of the previous hidden state should I consider when computing the new candidate?"

**Step 3: Compute the candidate hidden state**

$$
\tilde{h}_t = \tanh(x_t W_h + (r_t \odot h_{t-1}) U_h + b_h)
$$

- $\odot$ denotes element-wise multiplication
- $r_t \odot h_{t-1}$: the reset gate filters the previous hidden state

When $r_t$ is close to 0, the previous hidden state is ignored, and the candidate is computed mostly from the current input. When $r_t$ is close to 1, the full previous hidden state is used.

**Step 4: Compute the final hidden state**

$$
h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t
$$

This is a **linear interpolation** between the old hidden state and the candidate:
- When $z_t$ is close to 0: $h_t \approx h_{t-1}$ (keep the old state)
- When $z_t$ is close to 1: $h_t \approx \tilde{h}_t$ (use the new candidate)
- Values in between: blend of old and new

---

## How the update gate helps gradients

The key is the update equation:

$$
h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t
$$

The direct contribution from the previous state has a multiplier of $1-z_t$. When $z_t$ is near zero, that contribution stays close to its original size.

This path can preserve information over many steps. Gradients can still shrink, especially when the gate repeatedly replaces most of the previous state.

---

## A Concrete Example

Suppose we have:
- Input size: 3
- Hidden size: 2
- $x_t = [1.0, 0.5, -0.5]$
- $h_{t-1} = [0.8, -0.3]$

After computing with learned weights:

**Update gate:** $z_t = [0.7, 0.2]$
- First hidden unit will mostly update (0.7)
- Second hidden unit will mostly keep old value (0.2)

**Reset gate:** $r_t = [0.9, 0.1]$
- First unit uses most of previous hidden state
- Second unit ignores most of previous hidden state

**Candidate:** $\tilde{h}_t = [0.5, 0.9]$

**Final hidden state:**
- $h_t[0] = (1 - 0.7) \times 0.8 + 0.7 \times 0.5 = 0.24 + 0.35 = 0.59$
- $h_t[1] = (1 - 0.2) \times (-0.3) + 0.2 \times 0.9 = -0.24 + 0.18 = -0.06$

Result: $h_t = [0.59, -0.06]$

---

## GRU vs. LSTM

Both GRU and LSTM solve the vanishing gradient problem with gating. The differences:

**LSTM:**
- Three gates: input, forget, output
- Separate cell state and hidden state
- More parameters
- Slightly more expressive

**GRU:**
- Two gates: update, reset
- Single hidden state (no separate cell state)
- Fewer parameters (about 2/3 of LSTM)
- Often performs comparably to LSTM
- Faster to train due to fewer computations

GRU can be seen as a simplified LSTM that merges the cell state and hidden state, and combines the input and forget gates into a single update gate.

---

## Parameter Shapes

Let $D$ be the input width and $H$ the hidden width.

**Weight matrices (6 total):**
- $W_z, W_r, W_h$: each has shape $(D, H)$
- $U_z, U_r, U_h$: each has shape $(H, H)$

**Bias vectors (3 total):**
- $b_z, b_r, b_h$: each has shape $(H,)$

**Total parameters:** $3 \times (H \times D) + 3 \times (H \times H) + 3 \times H = 3H(D + H + 1)$

---

## Common Implementation Notes

**Computing both gates together.** The update and reset gates use the same input and previous state. Joining the two rows gives $D+H$ features. Each gate needs $H$ outputs, so the combined weight matrix has $D+H$ rows and $2H$ columns.

$$
[z_t\;r_t]=\sigma\left([x_t\;h_{t-1}]\begin{bmatrix}W_z&W_r\\U_z&U_r\end{bmatrix}+[b_z\;b_r]\right)
$$

**Batch processing:** In practice, inputs are batched, so $x_t$ has shape (batch_size, input_size) and all operations are vectorized across the batch dimension.

**Bidirectional GRU:** Process the sequence in both directions and concatenate the hidden states, capturing both past and future context.