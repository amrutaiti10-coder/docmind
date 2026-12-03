# Overfitting and Regularization

Overfitting happens when a model memorizes noise in the training data and then performs poorly on unseen data. A large gap between training accuracy and validation accuracy is the classic warning sign. Collecting more data is the most reliable cure, but regularization techniques help when more data is unavailable.

L2 regularization, also called weight decay, adds a penalty proportional to the squared magnitude of the weights and shrinks them toward zero. L1 regularization penalizes absolute values and tends to produce sparse models with many weights exactly equal to zero. Dropout randomly disables a fraction of neurons during training so the network cannot rely on any single unit. Early stopping halts training when validation loss stops improving. Data augmentation creates modified copies of training examples, such as flipped or cropped images, to teach invariances.
