import tensorflow as tf
from tensorflow.keras import layers
import numpy as np
import time

def get_time_stamp():
    ct = time.time()
    local_time = time.localtime(ct)
    data_head = time.strftime("%Y-%m-%d %H:%M:%S", local_time)
    data_secs = (ct - int(ct)) * 1000
    time_stamp = "%s.%03d" % (data_head, data_secs)
    stamp = ("".join(time_stamp.split()[0].split("-"))+"".join(time_stamp.split()[1].split(":"))).replace('.', '')
    return stamp

class h_swish(tf.keras.Model):
    def __init__(self):
        super(h_swish,self).__init__()
        self.h_swish=layers.ReLU(max_value=6)
    def call(self,x):
        return self.h_swish(x+3.)*x/6.

class SE(tf.keras.Model):
    def __init__(self, filters):
        super(SE,self).__init__()
        self.attention=tf.keras.Sequential([
            layers.GlobalAveragePooling2D(data_format='channels_last'),
            layers.Dense(units=filters,activation='relu'),
            layers.Dense(units=filters),
            h_swish(),
            layers.Reshape((1,1,filters))
        ])
        self.mul=layers.Multiply()
    def call(self, inputs):
        attention=self.attention(inputs)
        return self.mul([inputs,attention])

class conv_bn_activate(tf.keras.Model):
    def __init__(self,filters,kernel_size,strides,nl:str,WITH_BN:bool=True,WITH_SE:bool=False):
        super(conv_bn_activate,self).__init__()
        self.WITH_BN=WITH_BN
        self.WITH_SE=WITH_SE
        self.NL=nl
        self.filters=filters
        self.conv=tf.keras.Sequential([layers.Conv2D(filters=filters,kernel_size=kernel_size,strides=strides,padding='same')])
        if nl=='HS':
            self.AC=h_swish()
        elif nl=='RE':
            self.AC=layers.ReLU()
        if WITH_BN:
            self.BN=layers.BatchNormalization()
        if WITH_SE:
            self.SE=SE(filters)
        
    def call(self,inputs):
        outputs=self.conv(inputs)
        if self.WITH_BN:
            outputs=self.BN(outputs)
        if self.NL is not '':
            outputs=self.AC(outputs)
        if self.WITH_SE:
            outputs=self.SE(outputs)
        
        return outputs

class bneck(tf.keras.Model):
    def __init__(self,expand_filters,squeeze_filters,kernel_size,strides,WITH_SE:bool,nl:str):
        super(bneck,self).__init__()
        self.WITH_SE=WITH_SE
        if nl=='RE':
            self.conv_exp=tf.keras.Sequential([
                layers.Conv2D(filters=expand_filters,kernel_size=(1,1),strides=(1,1),padding='same'),
                layers.BatchNormalization(),
                layers.ReLU(6.),
                layers.DepthwiseConv2D(kernel_size=kernel_size,strides=strides,padding='same'),
                layers.BatchNormalization(),
                layers.ReLU(6.)
            ])
        elif nl=='HS':
            self.conv_exp=tf.keras.Sequential([
                layers.Conv2D(filters=expand_filters,kernel_size=(1,1),strides=(1,1),padding='same'),
                layers.BatchNormalization(),
                h_swish(),
                layers.DepthwiseConv2D(kernel_size=kernel_size,strides=strides,padding='same'),
                layers.BatchNormalization(),
                h_swish()
            ])
        else:
            raise ValueError
        if WITH_SE:
            self.se=SE(expand_filters)
        if nl=='RE':
            self.conv_squeeze=tf.keras.Sequential([
                layers.Conv2D(filters=squeeze_filters,kernel_size=(1,1),strides=(1,1),padding='same'),
                layers.BatchNormalization(),
                layers.ReLU(6.)
            ])
        elif nl=='HS':
            self.conv_squeeze=tf.keras.Sequential([
                layers.Conv2D(filters=squeeze_filters,kernel_size=(1,1),strides=(1,1),padding='same'),
                layers.BatchNormalization(),
                h_swish()
            ])

    def call(self,inputs):
        outputs=self.conv_exp(inputs)
        if self.WITH_SE:
            outputs=self.se(outputs)
        outputs=self.conv_squeeze(outputs)
        if outputs.shape==inputs.shape:
            return layers.add([outputs,inputs])
        else:
            return outputs

class mobilenetv3_small(tf.keras.Model):
    def __init__(self,class_num=3,include_top=True):
        super(mobilenetv3_small,self).__init__()
        self.include_top=include_top
        self.conv1=conv_bn_activate(filters=16,kernel_size=(3,3),strides=(2,2),nl='HS',WITH_SE=False)#HS
        self.bneck1=bneck(expand_filters=16,squeeze_filters=16,kernel_size=(3,3),strides=(2,2),WITH_SE=True,nl='RE')#True,RE
        self.bneck2=bneck(expand_filters=72,squeeze_filters=24,kernel_size=(3,3),strides=(2,2),WITH_SE=False,nl='RE')#False,RE
        self.bneck3=bneck(expand_filters=88,squeeze_filters=24,kernel_size=(3,3),strides=(1,1),WITH_SE=False,nl='RE')#False,RE
        self.bneck4=bneck(expand_filters=96,squeeze_filters=40,kernel_size=(5,5),strides=(2,2),WITH_SE=True,nl='HS')#True,HS
        self.bneck5=bneck(expand_filters=240,squeeze_filters=40,kernel_size=(5,5),strides=(1,1),WITH_SE=True,nl='HS')#True,HS
        self.bneck6=bneck(expand_filters=240,squeeze_filters=40,kernel_size=(5,5),strides=(1,1),WITH_SE=True,nl='HS')#True,HS
        self.bneck7=bneck(expand_filters=120,squeeze_filters=48,kernel_size=(5,5),strides=(1,1),WITH_SE=True,nl='HS')#True,HS
        self.bneck8=bneck(expand_filters=144,squeeze_filters=48,kernel_size=(5,5),strides=(1,1),WITH_SE=True,nl='HS')#True,HS
        self.bneck9=bneck(expand_filters=288,squeeze_filters=96,kernel_size=(5,5),strides=(2,2),WITH_SE=True,nl='HS')#True,HS
        if include_top:
            self.bneck10=bneck(expand_filters=576,squeeze_filters=96,kernel_size=(5,5),strides=(1,1),WITH_SE=True,nl='HS')#True,HS
            self.bneck11=bneck(expand_filters=576,squeeze_filters=96,kernel_size=(5,5),strides=(1,1),WITH_SE=True,nl='HS')#True,HS
            self.conv2=conv_bn_activate(filters=576,kernel_size=(1,1),strides=(2,2),nl='HS',WITH_SE=False)#True,HS
            self.outputs=tf.keras.Sequential([
                layers.GlobalAveragePooling2D(data_format='channels_last'),
                layers.Reshape([1,1,576]),
                conv_bn_activate(filters=1280,kernel_size=(1,1),strides=(1,1),nl='RE',WITH_SE=False,WITH_BN=False),#False,HS
                conv_bn_activate(filters=class_num,kernel_size=(1,1),strides=(1,1),nl='',WITH_SE=False,WITH_BN=False),
                layers.Reshape((class_num,)),
                layers.Softmax(axis=-1)
            ])
    
    def call(self,inputs):
        outputs1=self.conv1(inputs)
        outputs2=self.bneck1(outputs1)
        outputs3=self.bneck2(outputs2)
        outputs4=self.bneck3(outputs3)
        outputs5=self.bneck4(outputs4)
        outputs6=self.bneck5(outputs5)
        outputs7=self.bneck6(outputs6)
        outputs8=self.bneck7(outputs7)
        outputs9=self.bneck8(outputs8)
        outputs10=self.bneck9(outputs9)
        
        if self.include_top:
            outputs11=self.bneck10(outputs10)
            outputs12=self.bneck11(outputs11)
            outputs13=self.conv2(outputs12)
            outputs=self.outputs(outputs13)
            return outputs
        else:
            return outputs2,outputs3,outputs5,outputs10

class mobilenetv3_large(tf.keras.Model):
    def __init__(self,class_num=10,include_top=True):
        super(mobilenetv3_large,self).__init__()

        self.include_top=include_top
        self.conv1=conv_bn_activate(filters=16,kernel_size=(3,3),strides=(2,2),WITH_SE=False,nl='HS')
        self.bneck1=bneck(expand_filters=16,squeeze_filters=16,kernel_size=(3,3),strides=(1,1),WITH_SE=True,nl='RE')
        self.bneck2=bneck(expand_filters=64,squeeze_filters=24,kernel_size=(3,3),strides=(2,2),WITH_SE=False,nl='RE')
        self.bneck3=bneck(expand_filters=72,squeeze_filters=24,kernel_size=(3,3),strides=(1,1),WITH_SE=False,nl='RE')
        self.bneck4=bneck(expand_filters=72,squeeze_filters=40,kernel_size=(5,5),strides=(2,2),WITH_SE=True,nl='RE')
        self.bneck5=bneck(expand_filters=120,squeeze_filters=40,kernel_size=(5,5),strides=(1,1),WITH_SE=True,nl='RE')
        self.bneck6=bneck(expand_filters=120,squeeze_filters=40,kernel_size=(5,5),strides=(1,1),WITH_SE=True,nl='RE')
        self.bneck7=bneck(expand_filters=240,squeeze_filters=80,kernel_size=(3,3),strides=(2,2),WITH_SE=False,nl='HS')
        self.bneck8=bneck(expand_filters=200,squeeze_filters=80,kernel_size=(3,3),strides=(1,1),WITH_SE=False,nl='HS')
        self.bneck9=bneck(expand_filters=184,squeeze_filters=80,kernel_size=(3,3),strides=(1,1),WITH_SE=False,nl='HS')
        self.bneck10=bneck(expand_filters=184,squeeze_filters=80,kernel_size=(3,3),strides=(1,1),WITH_SE=False,nl='HS')
        self.bneck11=bneck(expand_filters=480,squeeze_filters=112,kernel_size=(3,3),strides=(1,1),WITH_SE=True,nl='HS')
        self.bneck12=bneck(expand_filters=672,squeeze_filters=112,kernel_size=(3,3),strides=(1,1),WITH_SE=True,nl='HS')
        self.bneck13=bneck(expand_filters=672,squeeze_filters=160,kernel_size=(5,5),strides=(1,1),WITH_SE=True,nl='HS')
        self.bneck14=bneck(expand_filters=672,squeeze_filters=160,kernel_size=(5,5),strides=(2,2),WITH_SE=True,nl='HS')
        self.bneck15=bneck(expand_filters=960,squeeze_filters=160,kernel_size=(5,5),strides=(1,1),WITH_SE=True,nl='HS')
        self.conv2=conv_bn_activate(filters=960,kernel_size=(1,1),strides=(1,1),WITH_SE=True,nl='HS')
        self.outputs=tf.keras.Sequential([
            layers.GlobalAveragePooling2D(data_format='channels_last'),
            layers.Reshape([1,1,960]),
            conv_bn_activate(filters=1280,kernel_size=(1,1),strides=(1,1),WITH_SE=False,nl='HS',WITH_BN=False),
            conv_bn_activate(filters=class_num,kernel_size=(1,1),strides=(1,1),WITH_SE=False,nl='HS',WITH_BN=False),
            layers.Reshape(class_num,),
            layers.Softmax(axis=-1)
        ])
    
    def call(self,inputs):
        outputs1=self.conv1(inputs)
        outputs2=self.bneck1(outputs1)
        outputs3=self.bneck2(outputs2)
        outputs4=self.bneck3(outputs3)
        outputs5=self.bneck4(outputs4)
        outputs6=self.bneck5(outputs5)
        outputs7=self.bneck6(outputs6)
        outputs8=self.bneck7(outputs7)
        outputs9=self.bneck8(outputs8)
        outputs10=self.bneck9(outputs9)
        outputs11=self.bneck10(outputs10)
        outputs12=self.bneck11(outputs11)
        outputs13=self.bneck12(outputs12)
        outputs14=self.bneck13(outputs13)
        outputs15=self.bneck14(outputs14)
        outputs16=self.bneck15(outputs15)
        outputs17=self.conv2(outputs16)
        outputs=self.outputs(outputs17)
        if self.include_top:
            return outputs
        else:
            return outputs5,outputs8,outputs15,outputs16