import sys 
sys.path.append("..")
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers,Sequential
from nets.resnet import *
from nets.mobilenetv2 import mobileNet_v2
from nets.mobilenetv3 import mobilenetv3_small
import numpy as np
import cv2

class conv_bn_relu(tf.keras.Model):
    def __init__(self, filters):
        super(conv_bn_relu,self).__init__()
        self.conv=Sequential([
            layers.Conv2D(filters=filters,kernel_size=(1,1),strides=(1,1),padding='same'),
            layers.BatchNormalization(),
            layers.ReLU(),
            layers.DepthwiseConv2D(kernel_size=(3,3),strides=(1,1),padding='same'),
            layers.BatchNormalization(),
            layers.ReLU(),
            layers.UpSampling2D(size=(2,2))
        ])
    def call(self,inputs):
        return self.conv(inputs)

class DBNet(tf.keras.Model):
    def __init__(self,input_shape=(None,None,3),backbone='mobilenetv2',is_train=False):
        super(DBNet,self).__init__()

        if backbone=='resnet18':
            resnet=ResNet(input_shape=input_shape,include_top=False)
            self.backbone = tf.keras.models.Model(inputs=resnet.input,\
                                                outputs=[resnet.get_layer(name=n).output for n in ['block_2','block_3','block_4']])
            self.filter_list=[]
        if backbone=='mobilenetv2':
            mobilenetv2=mobileNet_v2(input_shape=input_shape,include_top=False)
            self.backbone = tf.keras.models.Model(inputs=mobilenetv2.input,\
                                                outputs=[mobilenetv2.get_layer(name=n).output for n in ['bottleneck_1_2','bottleneck_2_2','bottleneck_4_2','bottleneck_6_0']])
            self.filter_list=[96,32,24]
        if backbone=='mobilenetv3':
            self.backbone=mobilenetv3_small(include_top=False)
            self.filter_list=[40,24,16]
        else:
            pass
        
        self.is_train=is_train

        self.cbr1=conv_bn_relu(filters=self.filter_list[0])
        self.cbr2=conv_bn_relu(filters=self.filter_list[1])
        self.cbr3=conv_bn_relu(filters=self.filter_list[2])

        self.score=Sequential([layers.Conv2DTranspose(filters=32,kernel_size=(3,3),strides=(2,2),padding='same',use_bias=False),
                                layers.BatchNormalization(),
                                layers.ReLU(6.),
                                layers.Conv2DTranspose(filters=1,kernel_size=(3,3),strides=(2,2),padding='same',activation='sigmoid')])
        
        if is_train:
            self.threshold=Sequential([layers.Conv2DTranspose(filters=32,kernel_size=(3,3),strides=(2,2),padding='same',use_bias=False),
                                        layers.BatchNormalization(),
                                        layers.ReLU(6.),
                                        layers.Conv2DTranspose(filters=1,kernel_size=(3,3),strides=(2,2),padding='same',activation='sigmoid')])

    def call(self,inputs):
        bb1,bb2,bb3,bb4=self.backbone(inputs)

        p4=layers.UpSampling2D(size=(8,8))(bb4)
        
        bb3=layers.Add()([bb3,self.cbr1(bb4)])
        p3=layers.UpSampling2D(size=(4,4))(bb3)
        
        bb2=layers.Add()([bb2,self.cbr2(bb3)])
        p2=layers.UpSampling2D(size=(2,2))(bb2)
        
        p1=layers.Add()([bb1,self.cbr3(bb2)])
    
        fuse=layers.concatenate([p1,p2,p3,p4],axis=-1)
        
        score=self.score(fuse)
        
        if self.is_train:
            thresh=self.threshold(fuse)
            
            binary=tf.divide(1,(1+tf.exp(-50*tf.subtract(score,thresh))))
            
            return score,thresh,binary,fuse
        else:
            return score

def OHEM(score_gt,_score_,thresh_gt,_thresh_,binary_gt,_binary_):
    score_mask=[]
    thresh_mask=[]
    binary_mask=[]

    neg_score=(1-score_gt)*_score_

    thresh_gt=np.where(thresh_gt<0.5,0.,1.)

    neg_binary=(1-binary_gt)*_binary_
    
    thresh_mask=score_gt+thresh_gt

    for i in range(score_gt.shape[0]):
        mask_t=np.zeros([score_gt.shape[1],score_gt.shape[2]],np.float32)
        pos_num=len(score_gt[i].ravel()[np.flatnonzero(score_gt[i])])
        neg_num=len(neg_score[i].ravel()[np.flatnonzero(neg_score[i])])
        if neg_num>3*pos_num:
            max_n_idx=np.argpartition(np.squeeze(neg_score[i]).ravel(), -3*pos_num)[-3*pos_num:]
            idx2d=np.unravel_index(max_n_idx, np.squeeze(neg_score[i]).shape)
            mask_t[idx2d]=1

            score_mask.append(np.expand_dims(mask_t,2)+score_gt[i])
        else:
            mask_t=np.ones([score_gt.shape[1],score_gt.shape[2]],np.float32)
            score_mask.append(np.expand_dims(mask_t,2))
    
    for i in range(binary_gt.shape[0]):
        mask_t=np.zeros([binary_gt.shape[1],binary_gt.shape[2]],np.float32)
        pos_num=len(binary_gt[i].ravel()[np.flatnonzero(binary_gt[i])])
        neg_num=len(neg_binary[i].ravel()[np.flatnonzero(neg_binary[i])])
        if neg_num>3*pos_num:
            max_n_idx=np.argpartition(np.squeeze(neg_binary[i]).ravel(), -3*pos_num)[-3*pos_num:]
            idx2d=np.unravel_index(max_n_idx, np.squeeze(neg_binary[i]).shape)
            mask_t[idx2d]=1

            binary_mask.append(np.expand_dims(mask_t,2)+binary_gt[i])
        else:
            mask_t=np.ones([binary_gt.shape[1],binary_gt.shape[2]],np.float32)
            binary_mask.append(np.expand_dims(mask_t,2))

    return np.array(score_mask).astype(np.float32),np.array(thresh_mask).astype(np.float32),np.array(binary_mask).astype(np.float32)


def score_loss(score_gt,score_pre,num=0):
    loss=-score_gt*tf.math.log(score_pre+1e-6)-(1-score_gt)*tf.math.log(1-score_pre+1e-6)
    return tf.reduce_sum(loss)/num
                                                                                   
def thresh_loss(thresh_gt,thresh_pre,num=0):
    loss=tf.math.abs(thresh_gt-thresh_pre)
    loss=tf.reduce_sum(loss)/num
    return loss

def binary_loss(binary_gt,binary_pre,num=0):
    loss=-binary_gt*tf.math.log(binary_pre+1e-6)-(1-binary_gt)*tf.math.log(1-binary_pre+1e-6)
    return tf.reduce_sum(loss)/num