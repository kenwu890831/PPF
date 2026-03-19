"""
This file contains the custom layers used in the ODDP paper
(including the layers adopted in different experimental architectures).

Custom layers:
PM_fusion, Residual_block, Residual_FCN, Gating, Self_Attention

Before using these custom layers, please import this file as follows:

Import all:
from ..layer_class.layer import *

Import specific layer:
from ..layer_class.layer import PM_fusion

@Author yuhui.yang
"""
import tensorflow as tf
from keras.layers import Layer, Conv2D, BatchNormalization, BatchNormalization, ReLU, Reshape
from keras import backend as K
import numpy as np

class PM_fusion(Layer):
    """Time-series fusion layer.

    For the formula, please refer to Section 3.2.3 
    "Fusion of Temporal Learning Results" in the paper.

    Input shape:
        (batch_size, 5, 5, 25*2)

    Output shape:
        (batch_size, 5, 5, 25)

    Before using PM_fusion, all temporal segment outputs must be concatenated,
    since this custom layer only accepts a single input tensor.

    Example usage in ODDP (recent and periodic learning):

    ```python
    from ..layer_class.layer import PM_fusion

    Edge_d = keras.Input(shape=(batch_size, 5, 5, 25))
    Edge_w = keras.Input(shape=(batch_size, 5, 5, 25))
    combined = concatenate([Edge_d, Edge_w], axis=-1)
    combined = PM_fusion(segment_number=2)(combined)
    ```

    Args:
        segment_number: number of temporal segments.
                        In ODDP, there are two segments (recent and periodic).
    """
	def __init__(self, segmemt_number,  **kwargs):
		# Number of temporal segments; in ODDP, there are two (recent and periodic), so segment_number = 2
		self.segmemt_number = segmemt_number
		super(PM_fusion, self).__init__(**kwargs)

	def build(self, input_shape):
		# Create trainable weight matrices; generate one weight tensor per temporal segment,
# each with the same spatial dimensions as the input
		self.kernel = self.add_weight(name = 'kernel',
									  shape = ( self.segmemt_number,input_shape[1],input_shape[2],25),
									  initializer = 'uniform',
									  trainable = True)
		
        
		# Must be called at the end of the build method
		super(PM_fusion, self).build(input_shape)  

	def call(self, x):
		# Multiply the recent temporal segment output by its corresponding learnable weights
		Xd = x[:,:,:,:25] * self.kernel[0]
		
        # Multiply the periodic temporal segment output by its corresponding learnable weights
		Xw = x[:,:,:,25:] * self.kernel[1]
			
        # Combine the results via element-wise addition
		output =  Xd + Xw
			
		print('PM',output.shape)
		return output

	def compute_output_shape(self, input_shape):
		return (input_shape[0], input_shape[1],input_shape[2],input_shape[3])

	def get_config(self):
		config = super().get_config().copy()
		return config	
	
class Residual_block(Layer):
    """Residual block layer (used inside Residual_FCN).

    Each block consists of:
        - Batch Normalization
        - Convolution
        - ReLU activation

    Refer to Section 3.2.2 
    "Temporal Learning with Residual Blocks" in the paper.

    Example (recent learning with 3 previous days):

    Input:
        (batch_size, 5, 5, filters=128)

    Output:
        (batch_size, 5, 5, filters=128)

    Example usage:

    ```python
    from ..layer_class.layer import Residual_block

    input = keras.Input(shape=(batch_size, 5, 5, 128))
    block = Residual_block(output_dim=128, kernel_size=(3, 3))(input)
    ```

    Args:
        output_dim: number of convolution filters.
        kernel_size: size of the convolution kernel.
    """

	def __init__(self, output_dim, kernel_size,**kwargs):
		super(Residual_block, self).__init__(**kwargs) 
		self.output_dim = output_dim
		self.kernel_size = kernel_size
		self.batch1 = BatchNormalization()
		self.cnn1 = Conv2D(self.output_dim, self.kernel_size,padding = 'same',kernel_initializer = 'glorot_uniform')
		self.relu1 = ReLU()

	def call(self, x):
		# Preserve the original input for residual connection
		origin = x
		
        # 進行批次、卷積、relu
		n_x = self.batch1(x)
		n_x = self.cnn1(n_x)
		n_x = self.relu1(n_x)
		
		# Apply residual connection by adding the transformed output to the original input
		x = origin + n_x
		
		return x
	
	def get_config(self):
		config = super().get_config().copy()
		config.update({
            'output_dim': self.output_dim,
			'kernel_size' : self.kernel_size,
        })
		return config

class Residual_FCN(Layer):
    """Fully Convolutional Network with Residual Blocks.

    Refer to Section 3.2.2 
    "Temporal Learning with Residual FCN" in the paper.

    Example (recent learning with 3 previous days):

    Input:
        (batch_size, 5, 5, 25*3)

    Output:
        (batch_size, 5, 5, output_dim=25)

    Example usage:

    ```python
    from ..layer_class.layer import Residual_FCN

    inputEdge_d = keras.Input(shape=(batch_size, 5, 5, 25*3))
    Edge_d = Residual_FCN(
        output_dim=25,
        blocks_number=3,
        block_filters=128,
        kernel_size=(3,3)
    )(inputEdge_d)
    ```

    Args:
        output_dim: number of output filters.
        blocks_number: number of residual blocks.
        block_filters: number of filters inside each residual block.
        kernel_size: convolution kernel size.
        kernel_regularizer: optional convolution regularizer.
    """

	def __init__(self, output_dim, blocks_number, block_filters, kernel_size, kernel_regularizer = None, **kwargs):
		self.output_dim = output_dim
		self.kernel_size = kernel_size
		self.block_filters = block_filters
		self.blocks_number = blocks_number
		self.kernel_regularizer = kernel_regularizer
		self.listLayers = []

		# Build a stacked structure; if five blocks are specified, apply the residual block five times
		for i in range(blocks_number):
			self.listLayers.append(Residual_block(self.block_filters,self.kernel_size))
			
		if self.kernel_regularizer == None :
			self.cnn1 = Conv2D(25, (1,1),padding = 'same',use_bias = True)
			self.cnn2 = Conv2D(self.block_filters, self.kernel_size,padding = 'same')
			self.cnn3 = Conv2D(self.output_dim, self.kernel_size,padding = 'same' )
			
		else:
			self.cnn1 = Conv2D(25, (1,1),padding = 'same',kernel_initializer = 'glorot_uniform',use_bias = True)
			self.cnn2 = Conv2D(self.block_filters, self.kernel_size,padding = 'same',use_bias = True)
			self.cnn3 = Conv2D(self.output_dim, self.kernel_size,padding = 'same',kernel_regularizer = self.kernel_regularizer)
		
		super(Residual_FCN, self).__init__(**kwargs)
	def call(self, x):
		x = self.cnn1(x)
		x = self.cnn2(x)

		# Execute each residual block sequentially
		for layer in self.listLayers.layers:
			x = layer(x)
		x = self.cnn3(x)
		return x
	def get_config(self):

		config = super().get_config().copy()
		config.update({
            'output_dim': self.output_dim,
			'kernel_size' : self.kernel_size,
			'block_filters': self.block_filters ,
		 	'blocks_number': self.blocks_number ,
			'kernel_regularizer':self.kernel_regularizer
        })
		return config

class Gating(Layer):
    """Gating mechanism layer.

    Refer to Section 4.3, Equation (8) in the paper.

    Example (node feature learning in ODDP):

    Node features (25, 9) must first be reshaped into (5, 5, 9).

    Input:
        (batch_size, 5, 5, 9)

    Output:
        (batch_size, 5, 5, 1)

    Example usage:

    ```python
    from ..layer_class.layer import Gating

    inputNode = keras.Input(shape=(batch_size, 25, 9))
    Node = Reshape((5, 5, 9))(inputNode)
    Node = Gating()(Node)
    ```
    """
	def __init__(self, **kwargs):
		super(Gating, self).__init__(**kwargs)

	def build(self, input_shape):
		# Create trainable weight matrix
		self.kernel = self.add_weight(name = 'kernel',
									  shape = (input_shape[1], input_shape[2], input_shape[3]),
									  initializer = 'uniform',
									  trainable = True)

		self.bias = self.add_weight(shape = (1,1),                  
                                        name = 'bias',
                                        initializer = 'zeros',
										trainable = True)
		
		# Must be called at the end of the build method
		super(Gating, self).build(input_shape)

	def call(self, x):
		
		output_list  = []

		# Assign learnable weights to all features within each district and compute their inner product,
# resulting in an output of shape (5, 5, 1)
		for i in range(5):
			for j in range(5):
				a = x[:,i,j,:]
				a = tf.expand_dims(a, 1)
				# a = (1, 1, 25) performs an inner product with kernel(1, 1, 25)
                # to produce a single gating value representing the learned feature importance for the district
				Fij = K.sigmoid(K.dot(a, K.reshape(self.kernel[i,j,:], (a.shape[2], 1)))) + self.bias	
				
				output_list.append(Fij)
		# 25 administrative districts, each producing one gating value (1, 1, 25)
		print(output_list)
		outputs = tf.stack(output_list, axis = -1)
		
		# Reshape to (5, 5, 1)
		outputs = Reshape((5, 5, 1))(outputs)
		
		print('outputs',outputs.shape)
		return outputs

	def compute_output_shape(self, input_shape):
		return (input_shape[0], input_shape[1], input_shape[2],1)
	
class Self_Attention(Layer):
    """Self-attention layer.

    Refer to Section 4.3, Equation (9) in the paper.

    Example (node feature learning in ODDP):

    Input:
        (batch_size, 5, 5, 9)

    Output:
        (batch_size, 5, 5, 25)

    Example usage:

    ```python
    from ..layer_class.layer import Self_Attention

    inputNode = keras.Input(shape=(batch_size, 25, 9))
    Node = Self_Attention(output_dim=25)(Node)
    ```

    Args:
        output_dim: output dimensionality.
    """

	def __init__(self, output_dim, **kwargs):
		self.output_dim = output_dim
		super(Self_Attention, self).__init__(**kwargs)

	def build(self, input_shape):
		# Create trainable projection matrices for Q, K, and V
		self.kernel = self.add_weight(name = 'kernel',
									  shape = (3, input_shape[2],self.output_dim ),
									  initializer = tf.keras.initializers.GlorotUniform(seed = None),
									  trainable = True)
		# Must be invoked at the end of the build method
		super(Self_Attention, self).build(input_shape) 

	def call(self, x):
		WQ = K.dot(x, self.kernel[0])
		WK = K.dot(x, self.kernel[1])
		WV = K.dot(x, self.kernel[2])

		print("WQ.shape", WQ.shape)

		print("K.permute_dimensions(WK, [0, 2, 1]).shape", K.permute_dimensions(WK, [0, 2, 1]).shape)

		QK = K.batch_dot(WQ, K.permute_dimensions(WK, [0, 2, 1]))

		QK = QK / (self.output_dim ** 0.5)

		QK = K.softmax(QK)

		print("QK.shape", QK.shape)

		V = K.batch_dot(QK, WV)

		return V

	def compute_output_shape(self, input_shape):
		return (input_shape[0], input_shape[1], self.output_dim)
