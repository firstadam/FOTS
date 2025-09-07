'''
Author: your name
Date: 2020-12-14 13:53:34
LastEditTime: 2020-12-14 16:36:30
LastEditors: Please set LastEditors
Description: In User Settings Edit
FilePath: \DBNet_1.0.0\model\mobilenetv2.py
'''
import tensorflow as tf
import tensorflow.keras.layers as layers
import numpy as np

def bottleneck(x,filters,expend=1,strides=(1,1),name='bottleneck'):
    inputs=x
    if strides==(1,1):
        x=layers.Conv2D(expend*x.shape[-1],kernel_size=1,padding='same')(x)
        x=layers.BatchNormalization()(x)
        x=layers.ReLU(6.)(x)
        x=layers.DepthwiseConv2D(3,strides=strides,padding='same')(x)
        x=layers.BatchNormalization()(x)
        x=layers.ReLU(6.,name=name+'_relu6_1')(x)
        x=layers.Conv2D(filters,kernel_size=1,padding='same')(x)
        if filters==inputs.shape[-1] and inputs.shape[-2]==x.shape[-2]:
            x=layers.BatchNormalization()(x)
            x=layers.Add(name=name)([inputs,x])
        else:
            x=layers.BatchNormalization(name=name)(x)
    if strides==(2,2):
        x=layers.Conv2D(expend*x.shape[-1],kernel_size=1,padding='same')(x)
        x=layers.BatchNormalization()(x)
        x=layers.ReLU(6.,name=name+'_relu6_1')(x)
        x=layers.DepthwiseConv2D(3,strides=strides,padding='same')(x)
        x=layers.BatchNormalization()(x)
        x=layers.ReLU(6.,name=name+'_relu6_2')(x)
        x=layers.Conv2D(filters,kernel_size=1,padding='same')(x)
        x=layers.BatchNormalization(name=name)(x)
    return x

def mobileNet_v2(input_shape,classes=3,training=False,depth_multiplier =1.0,include_top=True):
    
    x_input=layers.Input(shape=input_shape,name='input')

    x=layers.Conv2D(32*depth_multiplier,3,strides=(2,2),padding='same')(x_input)
    x=layers.BatchNormalization()(x)
    x=layers.ReLU(6.,name='input_relu6')(x)

    x=bottleneck(x,filters=16*depth_multiplier,name='bottleneck_0_0')

    x=bottleneck(x,filters=24*depth_multiplier,expend=6,strides=(2,2),name='bottleneck_1_1')
    x=bottleneck(x,filters=24*depth_multiplier,expend=6,strides=(1,1),name='bottleneck_1_2')

    x=bottleneck(x,filters=32*depth_multiplier,expend=6,strides=(2,2),name='bottleneck_2_0')
    x=bottleneck(x,filters=32*depth_multiplier,expend=6,strides=(1,1),name='bottleneck_2_1')
    x=bottleneck(x,filters=32*depth_multiplier,expend=6,strides=(1,1),name='bottleneck_2_2')

    x=bottleneck(x,filters=64*depth_multiplier,expend=6,strides=(2,2),name='bottleneck_3_0')
    x=bottleneck(x,filters=64*depth_multiplier,expend=6,strides=(1,1),name='bottleneck_3_1')
    x=bottleneck(x,filters=64*depth_multiplier,expend=6,strides=(1,1),name='bottleneck_3_2')
    x=bottleneck(x,filters=64*depth_multiplier,expend=6,strides=(1,1),name='bottleneck_3_3')

    x=bottleneck(x,filters=96*depth_multiplier,expend=6,strides=(1,1),name='bottleneck_4_0')
    x=bottleneck(x,filters=96*depth_multiplier,expend=6,strides=(1,1),name='bottleneck_4_1')
    x=bottleneck(x,filters=96*depth_multiplier,expend=6,strides=(1,1),name='bottleneck_4_2')

    x=bottleneck(x,filters=160*depth_multiplier,expend=6,strides=(2,2),name='bottleneck_5_0')
    x=bottleneck(x,filters=160*depth_multiplier,expend=6,strides=(1,1),name='bottleneck_5_1')
    x=bottleneck(x,filters=160*depth_multiplier,expend=6,strides=(1,1),name='bottleneck_5_2')

    x=bottleneck(x,filters=320*depth_multiplier,expend=6,strides=(1,1),name='bottleneck_6_0')

    if include_top:
        if depth_multiplier>=1.0:
            x=layers.Conv2D(1280*depth_multiplier,kernel_size=1,padding='same')(x)
        else:
            x=layers.Conv2D(1280,kernel_size=1,strides=(1,1),padding='same')(x)
        
        x=layers.BatchNormalization()(x)
        x=layers.ReLU(6.,name='output_relu6')(x)
        x=layers.GlobalAveragePooling2D(data_format='channels_last')(x)
        x=layers.Reshape(target_shape=(1,1,x.shape[-1]))(x)    
        x=layers.Conv2D(classes,kernel_size=1,strides=(1,1),padding='same')(x)
        
        x=layers.Activation('softmax')(x)
        output=layers.Reshape(target_shape=(classes,))(x)

        return tf.keras.models.Model(inputs=x_input,outputs=output)
    else:
        return tf.keras.models.Model(inputs=x_input,outputs=x)










