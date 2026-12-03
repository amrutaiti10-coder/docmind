# Gradient Descent and Optimizers

Gradient descent minimizes a loss function by repeatedly moving the model parameters in the direction of the negative gradient. The learning rate controls the step size, and a value that is too large makes training diverge while a value that is too small makes it painfully slow. Stochastic gradient descent estimates the gradient from a small mini-batch instead of the full dataset, which makes each step cheap and adds helpful noise.

Momentum accumulates an exponentially decaying average of past gradients, which smooths the updates and helps the optimizer roll through narrow valleys. Adam combines momentum with per-parameter adaptive learning rates by tracking both the first and second moments of the gradients. Adam includes a bias correction term because its moment estimates start at zero. Many practitioners pair Adam with a learning rate schedule such as cosine decay or linear warmup to stabilize early training.
