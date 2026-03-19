"""
Model training script for ODDP framework.

@Author yuhui.yang
"""
#%matplotlib inline

# Import dataset loading functions
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from load_data.data import dataset_a

# Import custom layer modules
from layer_class.layer import *

# Import required libraries
import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np
from keras.models import Model
from keras.layers import Layer, Conv2D, Flatten, BatchNormalization, ReLU, Reshape, concatenate, Input
from keras import backend as K


# Clear previous training session
K.clear_session()


# Definition of input node feature configurations
input_node_feature = {0 : '所有點特徵', 
		    1 : '無政策', 2 :'無確診人數', 3 : '無疫苗',
			4 : '無政策 無確診人數', 5 : '無政策 無疫苗',6: '無確診人數 無疫苗', 
			7 : '無確診人數 無疫苗 無政策',
			8 : '確診人數僅用前一天', 9: '確診人數僅用前兩天'}
# Definition of input edge feature configurations
input_edge_feature = {
			0 : 't, t-1, t-2, t-6, t-13',
			1 : 't', 2 : 't, t-1', 3 :'t, t-1, t-2',
			4 : 't-6', 5 : 't-6, t-13',
			6 : 't, t-6',
			7 : 't, t-1, t-6',
			8 : 't, t-1, t-2, t-6'
			}

def ODDP_Model(
		week = 'weekday',

		input_node_feature = 0,
		node_regular = True,
		learning_node_model = 'Residual_FCN',
		node_filters = 64,
		node_Residual_blocks = 5,

		input_edge_feature = 0,
		edge_regular = True,
		edge_filters = 128,
		edge_Residual_blocks = 3,
		
		fusion_method = 'multi',
		
		epochs = 2000,
		batch_size = 28,
		learning_rate = 0.002
		):

    """
    Training function for ODDP framework.

    Default configuration corresponds to the original ODDP architecture 
    proposed in the paper.

    This function can execute:
        - ODDP
        - ODDP feature ablation experiments
        - ODDP_Gating
        - ODDP_Attention
        - ODDP_concat
        - ODDP_sum

    Example usage:

    ```python
    ODDP = ODDP_Model()

    ODDP_Gating = ODDP_Model(learning_node_model='Gating')

    ODDP_Attention = ODDP_Model(learning_node_model='Self_Attention')

    ODDP_concat = ODDP_Model(fusion_method='concat')

    ODDP_sum = ODDP_Model(fusion_method='sum')

    # Normalization experiment example
    ODDP = ODDP_Model(node_regular=False, edge_regular=True)

    # Pandemic feature ablation example (remove vaccine feature)
    ODDP = ODDP_Model(input_node_feature=3)

    # Edge temporal selection experiment (t, t-1)
    ODDP = ODDP_Model(input_edge_feature=2)
    ```

    Args:
        week (str):
            Dataset selection: 'weekday' | 'weekend'

        input_node_feature (int):
            Node feature selection index.
            See input_node_feature{} mapping.

        node_regular (bool):
            Whether to normalize node features.

        learning_node_model (str):
            Node feature learning module:
            'Residual_FCN' | 'Self_Attention' | 'Gating'

        node_filters (int):
            Number of filters in node Residual_FCN module.

        node_Residual_blocks (int):
            Number of residual blocks in node module.

        input_edge_feature (int):
            Edge feature temporal selection index.
            See input_edge_feature{} mapping.

        edge_regular (bool):
            Whether to normalize edge features.

        edge_filters (int):
            Number of filters in edge Residual_FCN module.

        edge_Residual_blocks (int):
            Number of residual blocks in edge module.

        fusion_method (str):
            Node-edge fusion strategy:
            'multi' | 'sum' | 'concat'

        epochs (int):
            Number of training epochs.

        batch_size (int):
            Batch size.

        learning_rate (float):
            Learning rate.
    """
		
# === Load dataset (weekday/weekend) ===

# data_X: OD demand input tensor with temporal features (size, 5, 5, 25, 5)
# node_X: node-level feature tensor (size, 25, 9)
# data_Y: ground-truth OD demand matrix (size, 25, 25)
	data_X ,node_X, data_Y = dataset_a(week)

# === Extract vaccine-related feature ===
	node_feature_vaccine_num = node_X[:,:,8]
	node_feature_vaccine_num = np.expand_dims(node_feature_vaccine_num, axis=-1)
	print(node_feature_vaccine_num.shape) 


# === Retrieve confirmed COVID-19 case features ===
	# Confirmed COVID-19 case counts
	if input_node_feature == 0 :
		# Confirmed COVID-19 case counts over the previous three days
		node_feature_covid = node_X[:,:,5:8] 

	elif input_node_feature == 8 :
		# Confirmed COVID-19 case counts over the previous two days
		node_feature_covid = node_X[:,:,5:7] 

	elif input_node_feature == 9 :
		# Confirmed COVID-19 case counts over the previous one days
		node_feature_covid = node_X[:,:,5:6] 

	print(node_feature_covid.shape) 

	# === Extract rainfall-related feature ===
	node_feature_rain = node_X[:,:,3]
	node_feature_rain = np.expand_dims(node_feature_rain, axis=-1)
	print(node_feature_rain.shape) 

	# === Extract policy-related features ===
	node_feature_policy = node_X[:,:,:3]
	print(node_feature_policy.shape) 

	# === Extract population-related feature ===
	node_feature_popula = node_X[:,:,4]
	node_feature_popula = np.expand_dims(node_feature_popula, axis=-1)
	print(node_feature_popula.shape) 

	# Apply normalization if enabled
	if node_regular:
		node_feature_vaccine_num = (node_feature_vaccine_num - np.amin(node_feature_vaccine_num))/ (np.amax(node_feature_vaccine_num)-np.amin(node_feature_vaccine_num))
		node_feature_covid = (node_feature_covid - np.amin(node_feature_covid))/ (np.amax(node_feature_covid)-np.amin(node_feature_covid))
		node_feature_rain = (node_feature_rain - np.amin(node_feature_rain)) / (np.amax(node_feature_rain)- np.amin(node_feature_rain))
		node_feature_popula = (node_feature_popula - np.amin(node_feature_popula)) / (np.amax(node_feature_popula) - np.amin(node_feature_popula))
	
	
	# Construct and store the selected node feature tensor
	if input_node_feature == 0 :
		# Default setting (all node features included)
		node_X =np.array([ np.concatenate([node_feature_vaccine_num[index],node_feature_covid[index],node_feature_rain[index],node_feature_policy[index],node_feature_popula[index]],axis=-1) for index in range(len(node_feature_covid))])
	
	elif input_node_feature == 1:	
		# Excluding policy-related features
		node_X =np.array([ np.concatenate([node_feature_vaccine_num[index],node_feature_covid[index],node_feature_rain[index],node_feature_popula[index]],axis=-1) for index in range(len(node_feature_covid))])
	
	elif input_node_feature == 2:
		# Without confirmed case counts
		node_X =np.array([ np.concatenate([node_feature_vaccine_num[index],node_feature_rain[index],node_feature_policy[index],node_feature_popula[index]],axis=-1) for index in range(len(node_feature_covid))])
	
	elif input_node_feature == 3:
		# Without vaccination feature
		node_X =np.array([ np.concatenate([node_feature_covid[index],node_feature_rain[index],node_feature_policy[index],node_feature_popula[index]],axis=-1) for index in range(len(node_feature_covid))])
	
	elif input_node_feature == 4:
		# Without policy-related features and confirmed case counts
		node_X =np.array([ np.concatenate([node_feature_vaccine_num[index],node_feature_rain[index],node_feature_popula[index]],axis=-1) for index in range(len(node_feature_covid))])
	
	elif input_node_feature == 5:
		# Without policy-related features and vaccination feature
		node_X =np.array([ np.concatenate([node_feature_covid[index],node_feature_rain[index],node_feature_popula[index]],axis=-1) for index in range(len(node_feature_covid))])
	
	elif input_node_feature == 6:
		# Without confirmed case counts and vaccination feature
		node_X =np.array([ np.concatenate([node_feature_rain[index],node_feature_policy[index],node_feature_popula[index]],axis=-1) for index in range(len(node_feature_covid))])
	
	elif input_node_feature == 7:
		# Without confirmed case counts, vaccination feature, and policy-related features
		node_X =np.array([ np.concatenate([node_feature_rain[index],node_feature_popula[index]],axis=-1) for index in range(len(node_feature_covid))])


	node_X = node_X.reshape(node_X.shape[0],node_X.shape[1],node_X.shape[2])
	print('node_dataset',node_X.shape)
	data_X = np.expand_dims(data_X, axis=-1)
	data_Y = np.expand_dims(data_Y, axis=-1)
	print(data_Y.shape)

	# === Apply normalization to edge features ===
	if edge_regular :
		if np.amax(data_X) >= np.amax(data_Y):
			max = np.amax(data_X)
		else:
			max = np.amax(data_Y)
		
		data_X = (data_X / max)
		data_Y = (data_Y / max)
	else : 
		# If normalization is not applied, set max = 1
		max = 1

	data_X = data_X.reshape(data_X.shape[0], data_X.shape[1], data_X.shape[2], data_X.shape[3], data_X.shape[4])
	data_Y = data_Y.reshape(data_Y.shape[0], data_Y.shape[1], data_Y.shape[2])


	# === Temporal feature selection ===
	if input_edge_feature == 0 :
		data_X = data_X

	elif input_edge_feature == 1 :
		# t
		data_X = data_X[:,:,:,:,0] 

	elif input_edge_feature == 2 :
		# t,t-1
		data_X = data_X[:,:,:,:,:2] 

	elif input_edge_feature == 3 :
		# t,t-1,t-2
		data_X = data_X[:,:,:,:,:3]

	elif input_edge_feature == 4 :
		# t-6
		data_X = data_X[:,:,:,:,3]

	elif input_edge_feature == 5 :
		# t-6,t-13
		data_X = data_X[:,:,:,:,3:]

	elif input_edge_feature == 6 :
		# t,t-6
		data_X = data_X[:,:,:,:,[0,3]]

	elif input_edge_feature == 7 :
		# t,t-1,t-6
		data_X = data_X[:,:,:,:,[0,1,3]]

	elif input_edge_feature == 8 :
		# t,t-1,t-2,t-6
		data_X = data_X[:,:,:,:,:4]
	
	print('data_X:', data_X.shape)


	# Shuffle the dataset
	np.random.seed(7)
	randomList = np.arange(len(data_X))
	np.random.shuffle(randomList)

	# Split dataset into 70% training, 10% validation, and 20% testing sets
	train_size = int((len(data_X)) * 0.7 )
	val_size = int((len(data_X))   * 0.1 )
	test_size = len(data_X) - train_size- val_size
	print(test_size)

	# Split node features into training, validation, and testing sets
	train_node, val_node,test_node, =  node_X[randomList[:train_size]], node_X[randomList[train_size:train_size+val_size]], node_X[randomList[train_size+val_size:]]
	print('點特徵(訓練,驗證,測試)',train_node.shape, val_node.shape,test_node.shape)
	
	# Split ground-truth OD demand into training, validation, and testing sets
	train_Y, val_Y,test_Y, = data_Y[randomList[:train_size]], data_Y[randomList[train_size:train_size+val_size]], data_Y[randomList[train_size+val_size:]] #data_Y[randomList[train_size+val_size:]]

	# === Split edge features into recent (daily) and periodic (weekly) components,
	#     and further divide them into training, validation, and testing sets ===

	# The recent and periodic components must be reshaped before being fed into
	# the edge learning module.

	# Example:
	# Original recent feature shape: (size, 5, 5, 25, 3)
	# Reshaped for edge learning module: (size, 5, 5, 25*3)
	if input_edge_feature == 0 :
		# Default setting (all temporal features included)
		train_X_d, val_X_d ,test_X_d  = data_X[:,:,:,:,:3][randomList[:train_size]], data_X[:,:,:,:,:3][randomList[train_size:train_size+val_size]], data_X[:,:,:,:,:3][randomList[train_size+val_size:]]
		train_X_w, val_X_w, test_X_w = data_X[:,:,:,:,3:][randomList[:train_size]], data_X[:,:,:,:,3:][randomList[train_size:train_size+val_size]], data_X[:,:,:,:,3:][randomList[train_size+val_size:]]
		
		# Reshape into the required input format for the model
		train_X_w = train_X_w.reshape(train_X_w.shape[0], train_X_w.shape[1], train_X_w.shape[2], train_X_w.shape[3]*train_X_w.shape[4])
		val_X_w = val_X_w.reshape(val_X_w.shape[0], val_X_w.shape[1], val_X_w.shape[2], val_X_w.shape[3]*val_X_w.shape[4])
		test_X_w = test_X_w.reshape(test_X_w.shape[0], test_X_w.shape[1], test_X_w.shape[2], test_X_w.shape[3]*test_X_w.shape[4])
		train_X_d = train_X_d.reshape(train_X_d.shape[0], train_X_d.shape[1], train_X_d.shape[2], train_X_d.shape[3]*train_X_d.shape[4])
		val_X_d = val_X_d.reshape(val_X_d.shape[0], val_X_d.shape[1], val_X_d.shape[2], val_X_d.shape[3]*val_X_d.shape[4])
		test_X_d = test_X_d.reshape(test_X_d.shape[0], test_X_d.shape[1], test_X_d.shape[2], test_X_d.shape[3]*test_X_d.shape[4])

	elif input_edge_feature == 1 :
		# t
		train_X_d, val_X_d ,test_X_d  = data_X[randomList[:train_size]], data_X[randomList[train_size:train_size+val_size]], data_X[randomList[train_size+val_size:]]
		
		# Reshape into the appropriate input shape for model ingestion
		train_X_d = train_X_d.reshape(train_X_d.shape[0], train_X_d.shape[1], train_X_d.shape[2], train_X_d.shape[3])
		val_X_d = val_X_d.reshape(val_X_d.shape[0], val_X_d.shape[1], val_X_d.shape[2], val_X_d.shape[3])
		test_X_d = test_X_d.reshape(test_X_d.shape[0], test_X_d.shape[1], test_X_d.shape[2], test_X_d.shape[3])

	elif input_edge_feature == 2 :
		# t,t-1
		train_X_d, val_X_d ,test_X_d  = data_X[randomList[:train_size]], data_X[randomList[train_size:train_size+val_size]], data_X[randomList[train_size+val_size:]]
		
		# Reshape to match the required input dimensions of the model
		train_X_d = train_X_d.reshape(train_X_d.shape[0], train_X_d.shape[1], train_X_d.shape[2], train_X_d.shape[3]*train_X_d.shape[4])
		val_X_d = val_X_d.reshape(val_X_d.shape[0], val_X_d.shape[1], val_X_d.shape[2], val_X_d.shape[3]*val_X_d.shape[4])
		test_X_d = test_X_d.reshape(test_X_d.shape[0], test_X_d.shape[1], test_X_d.shape[2], test_X_d.shape[3]*test_X_d.shape[4])

	elif input_edge_feature == 3 :
		# t,t-1,t-2
		train_X_d, val_X_d , test_X_d  = data_X[randomList[:train_size]], data_X[randomList[train_size:train_size+val_size]], data_X[randomList[train_size+val_size:]]
				
		# Transform into the model-compatible input shape
		train_X_d = train_X_d.reshape(train_X_d.shape[0], train_X_d.shape[1], train_X_d.shape[2], train_X_d.shape[3]*train_X_d.shape[4])
		val_X_d = val_X_d.reshape(val_X_d.shape[0], val_X_d.shape[1], val_X_d.shape[2], val_X_d.shape[3]*val_X_d.shape[4])
		test_X_d = test_X_d.reshape(test_X_d.shape[0], test_X_d.shape[1], test_X_d.shape[2], test_X_d.shape[3]*test_X_d.shape[4])


	elif input_edge_feature == 4 :
		# t-6
		train_X_w, val_X_w, test_X_w, = data_X[randomList[:train_size]], data_X[randomList[train_size:train_size+val_size]], data_X[randomList[train_size+val_size:]]
				
		# Reshape the tensor to conform to the model's input specifications
		train_X_w = train_X_w.reshape(train_X_w.shape[0], train_X_w.shape[1], train_X_w.shape[2], train_X_w.shape[3])
		val_X_w = val_X_w.reshape(val_X_w.shape[0], val_X_w.shape[1], val_X_w.shape[2], val_X_w.shape[3])
		test_X_w = test_X_w.reshape(test_X_w.shape[0], test_X_w.shape[1], test_X_w.shape[2], test_X_w.shape[3])

	elif input_edge_feature == 5 :
		# t-6,t-13
		train_X_w, val_X_w, test_X_w, = data_X[randomList[:train_size]], data_X[randomList[train_size:train_size+val_size]], data_X[randomList[train_size+val_size:]]
		
		# Reshape the data to the model-required input format
		train_X_w = train_X_w.reshape(train_X_w.shape[0], train_X_w.shape[1], train_X_w.shape[2], train_X_w.shape[3]*train_X_w.shape[4])
		val_X_w = val_X_w.reshape(val_X_w.shape[0], val_X_w.shape[1], val_X_w.shape[2], val_X_w.shape[3]*val_X_w.shape[4])
		test_X_w = test_X_w.reshape(test_X_w.shape[0], test_X_w.shape[1], test_X_w.shape[2], test_X_w.shape[3]*test_X_w.shape[4])
	
	elif input_edge_feature == 6 :
		# t,t-6
		train_X_d , val_X_d ,test_X_d  = data_X[:,:,:,:,:1][randomList[:train_size]], data_X[:,:,:,:,:1][randomList[train_size:train_size+val_size]], data_X[:,:,:,:,:1][randomList[train_size+val_size:]]
		train_X_w, val_X_w,test_X_w, = data_X[:,:,:,:,1:][randomList[:train_size]], data_X[:,:,:,:,1:][randomList[train_size:train_size+val_size]], data_X[:,:,:,:,1:][randomList[train_size+val_size:]]
		
		# Adjust the tensor dimensions to match the model input requirements
		train_X_d = train_X_d.reshape(train_X_d.shape[0], train_X_d.shape[1], train_X_d.shape[2], train_X_d.shape[3]*train_X_d.shape[4])
		val_X_d = val_X_d.reshape(val_X_d.shape[0], val_X_d.shape[1], val_X_d.shape[2], val_X_d.shape[3])
		test_X_d = test_X_d.reshape(test_X_d.shape[0], test_X_d.shape[1], test_X_d.shape[2], test_X_d.shape[3])
		train_X_w = train_X_w.reshape(train_X_w.shape[0], train_X_w.shape[1], train_X_w.shape[2], train_X_w.shape[3]*train_X_w.shape[4])
		val_X_w = val_X_w.reshape(val_X_w.shape[0], val_X_w.shape[1], val_X_w.shape[2], val_X_w.shape[3])
		test_X_w = test_X_w.reshape(test_X_w.shape[0], test_X_w.shape[1], test_X_w.shape[2], test_X_w.shape[3])

	elif input_edge_feature == 7 :
		# t,t-1,t-6
		train_X_d , val_X_d ,test_X_d  = data_X[:,:,:,:,:2][randomList[:train_size]], data_X[:,:,:,:,:2][randomList[train_size:train_size+val_size]], data_X[:,:,:,:,:2][randomList[train_size+val_size:]]
		train_X_w, val_X_w,test_X_w, = data_X[:,:,:,:,2:][randomList[:train_size]], data_X[:,:,:,:,2:][randomList[train_size:train_size+val_size]], data_X[:,:,:,:,2:][randomList[train_size+val_size:]]

		# Adjust the tensor dimensions to match the model input requirements
		train_X_d = train_X_d.reshape(train_X_d.shape[0], train_X_d.shape[1], train_X_d.shape[2], train_X_d.shape[3]*train_X_d.shape[4])
		val_X_d = val_X_d.reshape(val_X_d.shape[0], val_X_d.shape[1], val_X_d.shape[2], val_X_d.shape[3]*val_X_d.shape[4])
		test_X_d = test_X_d.reshape(test_X_d.shape[0], test_X_d.shape[1], test_X_d.shape[2], test_X_d.shape[3]*test_X_d.shape[4])
		train_X_w = train_X_w.reshape(train_X_w.shape[0], train_X_w.shape[1], train_X_w.shape[2], train_X_w.shape[3])
		val_X_w = val_X_w.reshape(val_X_w.shape[0], val_X_w.shape[1], val_X_w.shape[2], val_X_w.shape[3])
		test_X_w = test_X_w.reshape(test_X_w.shape[0], test_X_w.shape[1], test_X_w.shape[2], test_X_w.shape[3])

	elif input_edge_feature == 8 :
		# t,t-1,t-2,t-6
		train_X_d , val_X_d ,test_X_d  = data_X[:,:,:,:,:3][randomList[:train_size]], data_X[:,:,:,:,:3][randomList[train_size:train_size+val_size]], data_X[:,:,:,:,:3][randomList[train_size+val_size:]]
		train_X_w, val_X_w,test_X_w, = data_X[:,:,:,:,3:][randomList[:train_size]], data_X[:,:,:,:,3:][randomList[train_size:train_size+val_size]], data_X[:,:,:,:,3:][randomList[train_size+val_size:]]
		
		# Adjust the tensor dimensions to match the model input requirements
		train_X_d = train_X_d.reshape(train_X_d.shape[0], train_X_d.shape[1], train_X_d.shape[2], train_X_d.shape[3]*train_X_d.shape[4])
		val_X_d = val_X_d.reshape(val_X_d.shape[0], val_X_d.shape[1], val_X_d.shape[2], val_X_d.shape[3]*val_X_d.shape[4])
		test_X_d = test_X_d.reshape(test_X_d.shape[0], test_X_d.shape[1], test_X_d.shape[2], test_X_d.shape[3]*test_X_d.shape[4])
		train_X_w = train_X_w.reshape(train_X_w.shape[0], train_X_w.shape[1], train_X_w.shape[2], train_X_w.shape[3]*train_X_w.shape[4])
		val_X_w = val_X_w.reshape(val_X_w.shape[0], val_X_w.shape[1], val_X_w.shape[2], val_X_w.shape[3]*val_X_w.shape[4])
		test_X_w = test_X_w.reshape(test_X_w.shape[0], test_X_w.shape[1], test_X_w.shape[2], test_X_w.shape[3]*test_X_w.shape[4])

	

	assert K.image_data_format() == 'channels_last'

	# ======== Model Architecture ========

	# === Node Feature Learning Module ===

	# Input configuration
	inputNode = Input(shape=(25,node_X.shape[2],))

	Node = Flatten()(inputNode)

	if learning_node_model == 'Residual_FCN' :
		Node = Reshape((5, 5, node_X.shape[2]))(Node)
		Node = Residual_FCN(25, blocks_number = node_Residual_blocks, block_filters = node_filters, kernel_size = (1, 1), kernel_regularizer = 'l1')(Node)

	elif learning_node_model == 'Self_Attention' :
		Node = Self_Attention(25)(inputNode)
		Node = Flatten()(Node)
		Node = Reshape((5,5,25))(Node)

	elif learning_node_model == 'Gating' :
		Node = Flatten()(inputNode)
		Node = Reshape((5,5,9))(Node)
		Node = Gating()(Node)

	Node = Model(inputs = inputNode, outputs = Node)


	# === Edge Feature Learning Module ===
	if input_edge_feature in [1, 2, 3] : 
		# Experimental setting: edge features include only recent (daily) components

		# Input configuration: edge features from the previous X days
		inputEdge_d = Input(shape = (5, 5, train_X_d.shape[3],))

		# Recent (daily) temporal learning
		Edge_d = Residual_FCN(25, blocks_number = edge_Residual_blocks, block_filters = edge_filters, kernel_size = (3, 3))(inputEdge_d)

		Edge_d = Model(inputs = inputEdge_d, outputs = Edge_d)


	elif input_edge_feature in [4, 5] : 
		# Experimental setting: edge features include only periodic (weekly) components

		# Input configuration: edge features from the previous X weeks
		inputEdge_w = Input(shape = (5, 5, train_X_w.shape[3],))

		# Periodic (weekly) temporal learning
		Edge_w = Residual_FCN(25, blocks_number = edge_Residual_blocks, block_filters = edge_filters, kernel_size = (3, 3))(inputEdge_w)

		Edge_w = Model(inputs = inputEdge_w, outputs = Edge_w)
	
	else : 
		# Experimental setting: edge features include both recent (daily) and periodic (weekly) components

		# Input configuration: edge features from the previous X days
		inputEdge_d = Input(shape = (5, 5, train_X_d.shape[3],))

		# Recent (daily) temporal learning
		Edge_d = Residual_FCN(25, blocks_number = edge_Residual_blocks, block_filters = edge_filters, kernel_size = (3, 3))(inputEdge_d)

		Edge_d = Model(inputs = inputEdge_d, outputs = Edge_d)

		# Input configuration: edge features from the previous X weeks
		inputEdge_w = Input(shape = (5, 5, train_X_w.shape[3],))

		# Periodic (weekly) temporal learning
		Edge_w = Residual_FCN(25, blocks_number = edge_Residual_blocks, block_filters = edge_filters, kernel_size = (3, 3))(inputEdge_w)

		Edge_w = Model(inputs = inputEdge_w, outputs = Edge_w)


	
	if input_edge_feature in [1, 2, 3] : 
		# Experimental setting: edge features include only recent (daily) components
		combined = Edge_d.output

	elif input_edge_feature in [4, 5] : 
		# Experimental setting: edge features include only periodic (weekly) components
		combined = Edge_w.output
	
	else :
		# === Fusion of temporal learning outputs ===
		# Edge features include both recent (daily) and periodic (weekly) components
		combined = concatenate([Edge_d.output,Edge_w.output], axis= -1)
		combined = PM_fusion(segmemt_number = 2)(combined)


	# === Node–edge feature fusion ===
	if fusion_method == 'multi' : 
		# Fuse node and edge representations via element-wise multiplication
		combined = combined * Node.output

	elif fusion_method == 'concat' : 
		# Experimental setting: fuse node and edge representations via concatenation
		combined = PM_fusion(2)(concatenate([combined,Node.output]) )

	elif fusion_method == 'sum' : 	
		# Experimental setting: fuse node and edge representations via element-wise addition
		combined = combined + Node.output

	# === Final prediction output ===
	combined = Flatten()(combined)
	combined = Reshape((25, 25))(combined)



	# === Final model assembly ===
	if input_edge_feature in [1, 2, 3] : 
		# Experimental setting: edge features include only recent (daily) components
		model = Model(inputs=[Edge_w.input,Node.input], outputs = combined)

	elif input_edge_feature in [4, 5] : 
		# Experimental setting: edge features include only periodic (weekly) components
		model = Model(inputs=[Edge_d.input,Node.input], outputs = combined)
	
	else :
		# Edge features include both recent (daily) and periodic (weekly) components
		model = Model(inputs=[Edge_d.input,Edge_w.input,Node.input], outputs = combined)
	
	model.summary()

	# Configure training hyperparameters
	opt = tf.keras.optimizers.Adam(lr = learning_rate, epsilon = None,amsgrad = False)
	model.compile(optimizer = opt, loss = 'mse'  )

	# === Start model training ===
	if input_edge_feature in [1, 2, 3] : 
		# Experimental setting: edge features include only recent (daily) components
		history = model.fit([train_X_d, train_node], train_Y, batch_size = batch_size,
		      epochs = epochs, validation_data = ([val_X_d, val_node], val_Y), verbose = 0, shuffle = True)

	elif input_edge_feature in [4, 5] : 
		# Experimental setting: edge features include only periodic (weekly) components
		history = model.fit([train_X_w, train_node], train_Y, batch_size = batch_size,
			  epochs = epochs, validation_data = ([val_X_w, val_node], val_Y), verbose = 0,shuffle = True)
	
	else :
		# Edge features include both recent (daily) and periodic (weekly) components
		history = model.fit([train_X_d, train_X_w, train_node], train_Y, batch_size = batch_size,
		      epochs = epochs , validation_data = ([val_X_d, val_X_w, val_node], val_Y), verbose = 0, shuffle = True)
	
	# Save the trained model and corresponding weights
	# model.save('model_ODDP_' + week + '.h5')
	# model.save_weights('w_ODDP_' + week + '.h5')


	# === Perform model inference on the dataset ===
	if input_edge_feature in [1, 2, 3] : 
		# Experimental setting: edge features include only recent (daily) components

		# === Perform model inference on the dataset ===
		test_pre  = model.predict([test_X_d,test_node])
		# Predict on the seen dataset
		train_pre  = model.predict([train_X_d,train_node])
		# Predict on the seen dataset
		val_pre  = model.predict([val_X_d,val_node])


	elif input_edge_feature in [4, 5] : 
		# Experimental setting: edge features include only periodic (weekly) components
		
		# === Perform model inference on the dataset ===
		test_pre  = model.predict([test_X_w,test_node])
		# Predict on the seen dataset
		train_pre  = model.predict([train_X_w,train_node])
		# Predict on the seen dataset
		val_pre  = model.predict([val_X_w,val_node])
	
	else :
		# Edge features include both recent (daily) and periodic (weekly) components
			
		# Predict on the unseen dataset
		test_pre  = model.predict([test_X_d, test_X_w, test_node])
		# Predict on the seen dataset
		train_pre  = model.predict([train_X_d, train_X_w, train_node])
		# Predict on the seen dataset
		val_pre  = model.predict([val_X_d, val_X_w, val_node])



	# Rescale predictions back to the original scale; set negative predictions to zero
	# If no normalization was applied (max = 1), this rescaling step does not affect the original values
	rescale_train_pre = train_pre * max
	rescale_train_pre[rescale_train_pre < 0]  = 0
	rescale_train_Y = train_Y * max

	rescale_test_pre = test_pre * max
	rescale_test_pre[rescale_test_pre < 0] = 0
	rescale_test_Y = test_Y * max

	rescale_val_pre = val_pre * max
	rescale_val_pre[rescale_val_pre < 0]  = 0
	rescale_val_Y = val_Y * max

	# Compute evaluation metrics
	mae = tf.keras.metrics.MeanAbsoluteError()
	rmse = tf.keras.metrics.RootMeanSquaredError()
	mape = tf.keras.losses.MeanAbsolutePercentageError()

	print('test:','mae:',mae(rescale_test_Y, rescale_test_pre).numpy(),'mape:', mape(rescale_test_Y+1, rescale_test_pre+1).numpy(), 'rmse:', rmse(rescale_test_Y ,rescale_test_pre).numpy())
	print('train:','mae:',mae(rescale_train_Y, rescale_train_pre ).numpy(),'mape:', mape(rescale_train_Y+1, rescale_train_pre+1).numpy(), 'rmse:',rmse(rescale_train_Y, rescale_train_pre).numpy())
	print('val:','mae:',mae(rescale_val_Y, rescale_val_pre ).numpy(),'mape:', mape(rescale_val_Y+1, rescale_val_pre+1).numpy(), 'rmse:', rmse(rescale_val_Y, rescale_val_pre).numpy())

	# Convert predictions to integer type
	rescale_test_pre  = rescale_test_pre.astype('int32')
	rescale_test_Y  = rescale_test_Y.astype('int32')

	# Save predicted values and ground-truth values
	# np.savetxt('predict_' + week + '.txt', escale_test_pre.reshape(1,-1), fmt='%d', delimiter='\n')
	# np.savetxt('Y_' + week + '.txt', rescale_test_Y.reshape(1,-1), fmt='%d', delimiter='\n')

	# Print the first predicted sample and its corresponding ground-truth value
	print('P:', (rescale_test_pre[0].astype('int32')))
	print('T:', (rescale_test_Y[0]).astype('int32'))

	# list all data in history
	print(history.history.keys())

	# summarize history for loss
	plt.plot(history.history['loss'])
	plt.plot(history.history['val_loss'])
	plt.title('model loss')
	plt.ylabel('loss')
	plt.xlabel('epoch')
	plt.legend(['train', 'test'], loc='upper left')
	plt.show()

if __name__ == '__main__':
    ODDP_Model(learning_node_model = 'Gating')

