# Using VAEs to compete on ARC AGI 2 benchmark

This repo is about implementing a VAE model to compete on ARC AGI-2 benchmark. It aims at evaluating models at resolving pattern recognition tasks. 
The project was proposed by Prof. Martin Monperrus from KTH University as a coding exercise. 
VAE models offer interesting perspectives in terms of pattern recognition and we will here try to test some hypotheses on the ARC AGI-2 benchmark.
ARC-AGI-2 Presentation : https://docs.google.com/presentation/d/1hQrGh5YI6MK3PalQYSQs4CQERrYBQZue8PBLjjHIMgI/edit?usp=sharing
ARC-AGI-2 Technical Report :http://arcprize.org/blog/arc-agi-2-technical-report



Here is the structure of the project:
- README contains the info to run the scripts and the actual report
- Data is stored in the data folder
- Results and visualizations are stored in results folder
- Heuristics 1 and 2 have their own files

Here is the structure of the README file:
- Set up to run the scripts
- Introduction
- What are VAEs
- Heuristics
- Results
- Conclusion







## Setup

- Open terminal/command prompt
- Navigate to the project directory
  cd /path/to/ARC-AGI-2-main
- Verify Python is installed
  python --version
- (If using an IDE) Select Python 3.12 interpreter
- Run the setup script
  "python run_me_first.py"
  This script will create a virtual environment (`venv/`) with Python 3.12,
  install all dependencies (this can take up to 3-5 minutes) and verify the installation
  
 


### Running Heuristics

After setup, you can run each heuristic with its corresponding analysis:

1. Heuristic 1 (Naive Method):
   python heuristic_1.py
   python analysis_1.py

2. Heuristic 2 (Pattern Learning):
   python heuristic_2.py
   python analysis_2.py

3. Heuristic 3 (Dual VAE with Mapper):
   python heuristic_3.py
   python analysis_3.py

Results will be saved in:
- results_heuristic_1/
- results_heuristic_2/
- results_heuristic_3/



## Introduction
We have at our disposal a training set, an evaluation set and a test set. 
Each set contains challenges (tasks) and solutions.
Each task is composed of examples and test inputs. The examples are (input, output) pairs that allow us to visualize the pattern to transform the input matrix into the output matrix. We are then supposed to apply the same pattern to the test input to get the test output. 

This experiment shows that pattern recognition requires ingenuity as it is not easily captured by simple models. It might require significant computational force to support a lot of layers with high dimensions. 

I started by diving into the theory behind VAEs. Took on the math and thought about intuition behind it to make it my own. 
Then I thought of a small experiment that could lead to interpretable results: 
We are going to test two heuristics: the first is very naive and will serve as a baseline. The second will be a bit more sophisticated and use the lessons from the heuristic 1 results. Eventually, we will improve and be able to draw conclusions on what allowed us to improve, what is still causing problems and imagine plausible solutions. 


## What are VAEs

As I never used Variational Auto Encoders (VAE) before, I had to deep dive into the mechanisms behind them. 

I will mainly focus on the original work of [Diederik P Kingma](https://arxiv.org/search/stat?searchtype=author&query=Kingma,+D+P) https://arxiv.org/abs/1312.6114

From what I understand, VAEs emerge from traditional Auto Encoders (AE). The main issue with AE is that the latent space is composed of discrete points, leading the model to associate an input to a fixed latent encoding to a fixed output. This goes against any interpolation: in the latent space, the unknown middle point between two known points won't be decoded as the average or middle of the two known outputs and will most certainly be decoded into something chaotic. 

In a VAE, we encode inputs into distributions, not fixed points. We generate samples from these distributions and train the model to decode the expected output from each input's encoded distribution's sample. This makes the latent space continuous and trains the model to decode outputs continuously across the latent space. That allows interpolation: for any unknown point in the latent space, a point relatively close has already been sampled during training, meaning that the model has been trained to decode something relevant out of this point. Hence the decoded output from this unknown point will be a coherent generation. 

A VAE model follows this schema:

input ⇒ encoder ⇒ mean, variance ⇒ sample ⇒ decoder ⇒ output

There are two major operations that make VAEs truly innovative:

- The reparametrization trick

It allows the model to be trainable even though we cannot backpropagate directly from sampling. In fact, we generate a latent sample from encoded input x like this: z = mean + variance*epsilon with epsilon~N(0,1). That allows us to backpropagate the gradients through mean and variance and isolate the randomness into epsilon, which we are not interested in training. 

- The loss function

It's the one responsible for forcing the latent space to be continuous. 
Lθ,ϕ(x) = Ez∼qϕ(·|x)[ln pθ(x|z)] − DKL(qϕ(·|x) || pθ(·))


With:

- x: an observed input
- z: the encoding of x in the latent space (space of generated samples)
- θ: parameters of the decoder's network
- φ: parameters of the encoder's network

The first term represents the classic reconstruction loss: knowing the distribution of z when the input x is fixed, how successful are we at reconstructing x from our latent sample z. 

The second term is called KL divergence and differs from traditional loss functions. It behaves like a penalty: the more the latent space's distribution differs from pθ(.), usually a N(0,1), the higher the loss. 

Without it, the model would generate very distinct "mean" and relatively small "variance". This means that the latent space will be composed of small islands with very little land around them, very distant from each other. That is very much like the auto encoder latent space composed of fixed points. Whenever we try to encode an unknown input, there would be a super high probability that the encoding won't fall on an island. That means that the model won't know how to decode it and will most certainly generate something irrelevant out of this unknown sample. 

By forcing the latent space to be distributed as a N(0,1), we ensure that islands are close to each other and superpose, which allows the latent space to be covered with land, meaning that any sample generated in that space will be decoded as something coherent. 

From that understanding, I tried some heuristics to see how VAE models would perform on the ARC AGI 2 benchmark. 

## Heuristics

### 1. Naive VAE Baseline (Heuristic 1)

The first heuristic is intentionally naive to serve as a baseline. It attempts to learn a direct mapping from input grids to output grids without any effort to understand patterns. The model doesn't examine multiple examples together to identify patterns. 

The model uses a Variational Autoencoder (VAE) with three main components:

1. Encoder: Compresses variable sized input grids into a fixed size latent vector
   - Processes flattened grid cells through dense layers
   - Uses global pooling (mean + max pooling) to handle variable sized grids
   - Outputs latent parameters: z_mean and z_log_var for the VAE sampling

2. Decoder: Generates position specific features for each output cell
   - Takes the latent vector z and target dimensions as input
   - Uses positional encoding so the model knows where each cell is located
   - Combines latent features with position information to generate pixel specific features

3. Output Head: Converts position features to color predictions
   - Simple dense layers that output color class logits for each cell

The model receives the true output dimensions (height, width) so it doesn't need to predict them. This allows us to focus purely on the model's ability to learn pixel level patterns without any incentive to do so.

Regarding the training, we take all training examples and mix them together (no task grouping). We use VAE loss: reconstruction loss (cross-entropy) + β × KL divergence. The KL term regularizes the latent space to follow a standard normal distribution.



### 2. Pattern-Aware VAE (Heuristic 2)

Unlike Heuristic 1, this approach explicitly tries to understand patterns from example pairs and apply them to new inputs. Instead of treating each input-output pair independently, the model looks at all example pairs within a task together to learn the underlying transformation pattern, then applies that pattern to the test input.


The model uses a more sophisticated VAE architecture with six main components:

1. Grid Encoder: Encodes individual grids into embeddings
   - Uses convolutional layers (Conv2D) to extract spatial features
   - Preserves spatial structure (unlike Heuristic 1's global pooling)
   - Applies global average pooling only after feature extraction
   - Handles variable-sized grids by padding to 30×30 with masking

2. Pattern Encoder: Processes all example input-output pairs together
   - Encodes each pair (input embedding + output embedding) separately
   - Uses a SetTransformer with self-attention to allow examples to relate to each other
   - Outputs a pattern context representing the transformation rule

3. Test Input Encoder: Encodes the test input grid

4. Fusion: Combines pattern context with test input
   - Concatenates pattern embedding with test input embedding
   - Dense layers process the fused representation
   - Tells the model which pattern to apply to which input

5. VAE Bottleneck: Regularizes the latent space
   - Encodes fused input to latent parameters (z_mean, z_log_var)
   - Samples latent vector z using reparameterization trick

6. Decoder with cross attention: Generates output grid
   - Takes latent vector z as input
   - Applies cross attention to pattern context (allows looking back at examples)
   - Uses convolutional layers to generate output grid

All grids are padded to 30×30 (maximum size in all sets) with masking to indicate valid pixels. Also, the model receives true output dimensions (like Heuristic 1) to focus on pattern learning.

Regarding training, each training sample consists of: all example pairs from a task + the test cases. Examples are processed together, not independently, and pattern context captures the common transformation across examples.
We use the same VAE loss: reconstruction loss (categorical cross-entropy) + β × KL divergence.

We will see if the model can encode the pattern that transforms example inputs to their outputs.
This supposes that it learns that examples within a task share a common transformation pattern.
Then it needs to learn to apply the learned pattern to new test inputs to generate pixel-accurate predictions.





## Results
### Heuristic 1 interpretation of results 

Overall Performance
- Total Tasks Evaluated: 172
- Exact Matches: 0 (0.00%)
- Mean Pixel Accuracy: 20.74% ± 29.72%
- Median Pixel Accuracy: 0.00%
- Best Task Performance: 87.28% pixel accuracy
- Worst Task Performance: 0.00% pixel accuracy


Heuristic 1 completely failed due to posterior collapse. The model did not learn any meaningful patterns, it simply predicts solid blue grids for everything.


- β=1.0 is too high, causing KL regularization to overpower reconstruction
- Encoder learned to ignore inputs and output pure N(0,1) noise
- Decoder learned to predict the dataset's most common color (blue)
- Latent space encodes zero information
- 20.74% accuracy is purely by chance (when true outputs happen to be mostly blue)



We can see from input_output_construction file that all predictions are monochromatic, mostly blue. 
This is confirmed by the latent_space_sampling and latent_space_interpolation files: all samples are decoded as a blue matrix. 

We have 0 exact matches and 20.74% pixel accuracy.
The pixel accuracy comes from the dominant color of the matrix (blue) and does not mean that the model learned a pattern and successfully reconstructed part of the output. 


Explanations: 
The KL loss dropped significantly from 5 to inferior to e-4 during training. That means that our latent space became almost deterministic: blue matrix instead of a smooth, nuanced N(0,1) distributed space.
This can be caused by the beta parameter in the loss function that gives too much weight to the reparametrization component compared to the reconstruction component. Since by luck, the background color is blue for 20.74% of all pixels, the fixed blue matrix seems to be a good compromise for pixel accuracy and latent space distribution. We might need to reduce this beta to 0.5 or lower. 

Global pooling destroys spatial information: we have a lot of blue in this matrix, we see some features but we can't exactly locate them => we will reconstruct a blue matrix out of this input. We should use CNNs or transformers and see how they perform against global pooling. Or we could also restrain the model to fixed size matrices where all example pairs, input and output matrices are all the same size. 

Having all example pairs together in the input could enable the model to better learn the patterns.
It could be interesting to leverage few shot learning across example pairs. 


There is much to be done here on that naive heuristic to make it naive but realistic. 
I tried padding matrices to make them the same size because Keras models require fixed input shapes for batch processing. I could have trained different models for each size but since it doesn't really help the model to learn patterns that are identifiable through examples within tasks rather than matrices of the same size, I decided not to spend too much time on this heuristic. 
Still, it allowed me to test various approaches, fall into many traps especially with libraries' specificities. It would definitely be worth more exploration on what is feasible to be able to train a model to recognize a given pattern with a set of example matrices of different sizes.


Next Steps:
For Heuristic 2, we should:
1. Fix collapse using beta=0.01 to 0.1.
2. Replace global pooling, use CNNs or transformers to preserve spatial structure
3. Encode all training examples together, not independently


### Heuristic 2 interpretation of results 

Overall Results:
Total Test Cases: 172
Exact Matches: 0 (0.00%)

Pixel-Level Accuracy:
Mean: 34.46%
Median: 30.64%
Std Dev: 28.62%
Min: 0.00%
Max: 88.28%

Per-Task Statistics:
Tasks with >50% accuracy: 40
Tasks with >80% accuracy: 7
Tasks with perfect prediction: 0

Well, we still failed to predict outputs correctly. And the maximum 88% accuracy is only due to the fact that the expected output has a very dominant color that we successfully predicted in our monochromatic output.

Statistics alone don't tell us much. From the "random_task_predictions" file, we can see that we usually get the dominant color right. From the "CDF of pixel accuracies" graph in the statistics file, if we assume that the dominant color is present in 50% of the pixels of the matrix or more, we can estimate that we predict the right dominant color in 35% of cases. Which is consistent with the mean and median pixel accuracy. 

Distributions of pixel accuracies across matrices and across tasks are very similar, meaning that we usually have similar performance predicting output matrices within the same task. This makes sense: in tasks where the pattern won't cover lots of pixels, we can predict the dominant color and have a decent pixel accuracy, and on the contrary, for tasks where the pattern affects a lot of pixels, we show poor performance on all tests within the task. 

Still, a significant change compared to heuristic one is the ability of the model to generate non-monochromatic, non-trivial outputs. Still, the apparent randomness of the output raises other concerns about our principal mission: detect and apply patterns, not random colored pixels. 

On the training statistics in "training_history" file, we can see that we end up with KL divergence (beta = 0.01) and reconstruction errors of same magnitude. Decreasing beta forced the model to minimize the reconstruction loss even more but didn't increase performance by much: same std error, increase in mean should be due to pattern encoding.

In the "Pixel accuracy" graph, we can see that after 50 epochs, we end up around 88% pixel accuracy in our output prediction. Given the randomness of the latent input, this isn't due solely to reconstruction error but given the similar proportions of the reconstruction and KL loss, we can estimate that half of the missing 12% comes from reconstruction error. 




## Conclusion

The results of heuristic 2 made me think of two possible improvements. 
First, we could increase the number of epochs. As we see in the "pixel accuracy" graph in "training_history" image, the slope is indeed concave but still appears significantly positive at the 50 epochs level. This would increase pixel accuracy but in an artificial way since we don't detect or apply patterns correctly.
Secondly, we need to have better pattern encoding; global pooling isn't efficient. I read about attention-based pooling which we could implement in 2 or 3 SetTransformer layers. 
Also, fusion concatenation might be replaced by another method allowing the test input to be combined with relevant pattern information based on its similarity with a certain input example rather than treating all examples equally.


I really enjoyed this project. The theoretical part was super exciting as I love to dive into completely new things. It felt like as soon as I opened a door to explore a concept, I had to open 10 more. Then finally, after two or three days, things align and relevant reflections emerge.
Then I struggled to apply these concepts. As always, I had to go through heavy documentation. AI helped a lot at some points where I was stuck, getting errors I didn't understand from the libraries' complexity. Nonetheless, I got through even though it took longer than expected. Once the first heuristic was running, I drew conclusions, set up the second one that I had already thought of during my theoretical exploration. I had to go through another round of theoretical and operational documentation to apply improvements on SetTransformer, fusion and cross-attention. Most of the comments I made in the code were actually destined to myself, just to keep track of the format of outputs and what functions or libraries actually do. At that point, my main struggle was on engineering an architecture that preserves spatial information through the layers. Unfortunately, I did not find anything leading to satisfying results. However, I learned a lot of methods, tools and libraries along the way.
 
I will definitely renew these kinds of experiments as they are incredibly formative and I love the project-oriented exploration. The benchmark use case is super interesting as it gives directions and objective evaluation metrics that I otherwise struggle to define clearly.

Many thanks to Professor Martin Monperrus, KTH Royal Institute of Technology, for proposing this project instead of a classic coding exercise.

Don't hesitate to reach out to talk about this project ! 


Timothée THIBAULT
timotheethibault.tt@gmail.com