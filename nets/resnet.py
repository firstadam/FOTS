import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers,Sequential

#定义Basic Block
def BasicBlock(inputs,filter_num,stride,name=''):
    if stride != 1:
        identity=layers.Conv2D(filter_num, (1, 1), strides=stride)(inputs)
    else:
        identity=inputs
    #第一小块
    x = layers.DepthwiseConv2D(kernel_size=(3,3),padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU(6.)(x)
    x = layers.Conv2D(filter_num, kernel_size=(1, 1), strides=stride, padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU(6.)(x)
    #第二小块
    x = layers.DepthwiseConv2D(kernel_size=(3,3),padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU(6.)(x)
    x = layers.Conv2D(filter_num, kernel_size=(1, 1), strides=1, padding='same')(x)
    x = layers.BatchNormalization()(x)
        
    out = layers.add([x, identity])

    out=layers.ReLU(name=name)(out)

    return out

def build_resblock(inputs,filter_num,blocks,stride,layer_name):

    x=BasicBlock(inputs=inputs,filter_num=filter_num, stride=stride)
    for _ in range(1, blocks):
        x=BasicBlock(inputs=x,filter_num=filter_num,name=layer_name,stride=1)
    return x

#定义ResNet
def ResNet(input_shape,num_classes=10,include_top=True):

    x_input=layers.Input(shape=input_shape)
    
    x=layers.Conv2D(64, (3, 3), strides=(1, 1),padding='same')(x_input)
    x=layers.BatchNormalization()(x)
    x=layers.ReLU(6.)(x)
    x=layers.MaxPool2D(pool_size=(2, 2), strides=(1, 1), padding='same')(x)

    x = build_resblock(x,filter_num= 64,blocks=2,stride=1,layer_name='block_1')
    x = build_resblock(x,filter_num=128,blocks=2,stride=2,layer_name='block_2')#1/2
    x = build_resblock(x,filter_num=256,blocks=2,stride=2,layer_name='block_3')#1/4
    x = build_resblock(x,filter_num=512,blocks=2,stride=2,layer_name='block_4')#1/8
    
    if include_top:
        avgpool = layers.GlobalAveragePooling2D()(x)
        fc = layers.Dense(num_classes)(avgpool)

        return tf.keras.models.Model(inputs=x_input,outputs=fc)
    else:
        return tf.keras.models.Model(inputs=x_input,outputs=x)        

