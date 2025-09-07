import tensorflow as tf
import tensorflow_addons as tfa
from tensorflow.keras import layers,Sequential
import cv2
import numpy as np

class RNet(tf.keras.Model):
    def __init__(self):
        super().__init__()
        self.fh=8
        # self.ratio=ratio
    def call(self,input_feature,input_rbx):#input_rbx=h,w,tx,ty,theta
        up_feature=layers.UpSampling2D(size=(tf.shape(input_rbx)[0],tf.shape(input_rbx)[1]),interpolation='bilinear')
        mask=tf.where(input_rbx[:,:,:,0]>0,1,0)
        transform_1=tf.where(mask>=1,tf.cos(input_rbx[:,:,:,-1]),0)
        transform_2=tf.where(mask>=1,tf.sin(input_rbx[:,:,:,-1]),0)
        transform_3=tf.where(mask>=1,input_rbx[:,:,:,-3],0)
        transform_4=tf.where(mask>=1,-tf.sin(input_rbx[:,:,:,-1]),0)
        transform_5=transform_1
        transform_6=tf.where(mask>=1,0,0)
        transform_7=transform_6
        transform=tf.concat([transform_1,transform_2,transform_3,transform_4,transform_5,transform_6,transform_7],axis=-1)

        crop_features=tf.zeros(shape=[1,self.h,20*self.h,tf.shape(input_feature)[-1]],dtype=tf.float32)
        for i in range(tf.shape(input_feature)[0]):
            mask_idx=tf.where(mask[i]>=0)
            for j in range(tf.shape(mask_idx)[0]):
                crop_feature=tfa.image.transform(images=input_feature[i],transform=transform[i,mask_idx[j,0],mask_idx[j,1],:],interpolation='bilinear',
                output_shape=(self.h,tf.cast(self.h/input_rbx[i,mask_idx[j,0],mask_idx[j,1],0]*input_rbx[i,mask_idx[j,0],mask_idx[j,1],1],tf.int32)))
                crop_feature=tf.pad(crop_feature,tf.constant([[0,0],[0,20*self.h-tf.shape(crop_feature)[-2]]]))
                crop_features=tf.concat([crop_features,crop_feature],axis=0)
        return crop_features[1:,:,:,:]