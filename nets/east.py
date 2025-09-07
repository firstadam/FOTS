import tensorflow as tf
from tensorflow.keras import layers,Sequential
from nets.mobilenetv3 import mobilenetv3_small
from nets.mobilenetv2 import mobileNet_v2
import numpy as np
import cv2

class upsample(tf.keras.Model):
    def __init__(self):
        super(upsample,self).__init__()
        self.up=Sequential([
            # layers.Conv2DTranspose(filters=filters,kernel_size=(1,1),strides=(2,2),padding='same')
            layers.UpSampling2D(size=(2,2))
        ])
    def call(self,inputs):
        return self.up(inputs)

class conv_bn_relu(tf.keras.Model):
    def __init__(self, filters):
        super(conv_bn_relu,self).__init__()
        self.conv=Sequential([
            layers.Conv2D(filters=filters,kernel_size=(1,1),strides=(1,1),padding='same'),
            layers.BatchNormalization(),
            layers.LeakyReLU(),
            layers.DepthwiseConv2D(kernel_size=(3,3),strides=(1,1),padding='same'),
            layers.BatchNormalization(),
            layers.LeakyReLU()
        ])
    def call(self,inputs):
        return self.conv(inputs)

class EAST(tf.keras.Model):
    def __init__(self,backbone:str,with_rbx:bool=True,with_quad:bool=False,input_shape=(None,None,None,3)):
        super(EAST,self).__init__()
        self.WITH_RBX=with_rbx
        self.WITH_QUAD=with_quad

        if backbone=='mobilenetv3':
            self.backbone=mobilenetv3_small(include_top=False)
        elif backbone=='mobilenetv2':
            self.backbone=tf.keras.models.Model(inputs=mobileNet_v2(input_shape=input_shape,include_top=False).input,
                                                        outputs=[self.backbone.get_layer(name=n).output for n in ['bottleneck_1_2','bottleneck_2_2','bottleneck_4_2','bottleneck_6_0']])
        else:
            raise ValueError

        self.cbr1=conv_bn_relu(filters=40)
        self.cbr2=conv_bn_relu(filters=24)
        self.cbr3=conv_bn_relu(filters=16)
        self.cbr4=conv_bn_relu(filters=16)
        self.up1=upsample()
        self.up2=upsample()
        self.up3=upsample()

        self.score=Sequential([
                layers.Conv2DTranspose(filters=8,kernel_size=(3,3),strides=(2,2),padding='same',use_bias=False),
                layers.BatchNormalization(),
                layers.LeakyReLU(),
                layers.Conv2DTranspose(filters=1,kernel_size=(3,3),strides=(2,2),padding='same',activation='sigmoid')
            ])
        
        if with_rbx:
            self.rbx=Sequential([
                layers.Conv2DTranspose(filters=8,kernel_size=(3,3),strides=(2,2),padding='same',use_bias=False),
                layers.BatchNormalization(),
                layers.LeakyReLU(),
                layers.Conv2DTranspose(filters=5,kernel_size=(3,3),strides=(2,2),padding='same',activation='sigmoid')
            ])

        if with_quad:
            self.quad=Sequential([
                layers.Conv2DTranspose(filters=8,kernel_size=(3,3),strides=(2,2),padding='same'),
                layers.BatchNormalization(),
                layers.LeakyReLU(),
                layers.Conv2DTranspose(filters=8,kernel_size=(3,3),strides=(2,2),padding='same')
            ])

    def call(self, inputs):
        bb1,bb2,bb3,bb4=self.backbone(inputs)
        bb3=self.cbr1(layers.concatenate([self.up1(bb4),bb3],axis=-1))
        bb2=self.cbr2(layers.concatenate([self.up2(bb3),bb2],axis=-1))
        bb1=self.cbr3(layers.concatenate([self.up3(bb2),bb1],axis=-1))

        outputs=self.cbr4(bb1)

        score=self.score(outputs)
        if self.WITH_RBX:
            rbx=self.rbx(outputs)
        if self.WITH_QUAD:
            quad=self.quad(outputs)
        
        if self.WITH_RBX and not self.WITH_QUAD:
            return layers.concatenate([score,rbx],axis=-1),outputs
        elif not self.WITH_RBX and self.WITH_QUAD:
            return layers.concatenate([score,quad],axis=-1)
        elif self.WITH_RBX and self.WITH_QUAD:
            return layers.concatenate([score,rbx,quad],axis=-1)
        else:
            return score

def score_loss(pre_score,gt_score):
    gt_bg=1-gt_score
    pre_score_bg=pre_score.numpy()*gt_bg
    total_av_loss=0
    mask=[]
    for i in range(gt_score.shape[0]):
        pos_num=gt_score[i].sum()
        neg_num=gt_bg[i].sum()
        if neg_num>3*pos_num:
            mask_t=np.zeros([gt_score.shape[1],gt_score.shape[2]],np.float32)
            max_n_idx=np.argpartition(np.squeeze(pre_score_bg[i]).ravel(),int(-3*pos_num))[int(-3*pos_num):]
            idx2d=np.unravel_index(max_n_idx,np.squeeze(pre_score_bg[i]).shape)
            mask_t[idx2d]=1
            mask.append(mask_t+gt_score[i])
        else:
            mask_t=np.ones([gt_score.shape[1],gt_score.shape[2]],np.float32)
            mask.append(np.expand_dims(mask_t,2))
    loss=tf.reduce_sum((-gt_score*tf.math.log(pre_score+1e-6)-(1-gt_score)*tf.math.log(1-pre_score+1e-6))*np.array(mask).astype(np.float32))/np.array(mask).astype(np.float32).sum()
        
    return loss

def rbx_loss(pre_rbx,gt_rbx):
    mask=tf.where(tf.reduce_sum(gt_rbx[...,:4],axis=-1)>0,1.,0.)
    insection_h=tf.minimum(pre_rbx[:,:,:,0],gt_rbx[:,:,:,0])+tf.minimum(pre_rbx[:,:,:,1],gt_rbx[:,:,:,1])
    insection_w=tf.minimum(pre_rbx[:,:,:,2],gt_rbx[:,:,:,2])+tf.minimum(pre_rbx[:,:,:,3],gt_rbx[:,:,:,3])

    pre_rbx_h=pre_rbx[:,:,:,0]+pre_rbx[:,:,:,1]
    pre_rbx_w=pre_rbx[:,:,:,2]+pre_rbx[:,:,:,3]

    gt_rbx_h=gt_rbx[:,:,:,0]+gt_rbx[:,:,:,1]
    gt_rbx_w=gt_rbx[:,:,:,2]+gt_rbx[:,:,:,3]

    insection=insection_h*insection_w
    union=pre_rbx_h*pre_rbx_w+gt_rbx_h*gt_rbx_w-insection
    bx_loss=tf.where(mask>=1,-tf.math.log((insection+1.)/(union+1.)),0)
    r_loss=tf.where(mask>=1,1-tf.math.cos(pre_rbx[:,:,:,-1]-gt_rbx[:,:,:,-1]),0)
    rbx_loss=tf.reduce_sum(bx_loss)/tf.cast(tf.reduce_sum(mask),dtype=tf.float32)+tf.reduce_sum(r_loss)/tf.cast(tf.reduce_sum(mask),dtype=tf.float32)

    return rbx_loss

def smooth_l1_loss(y_pred,y_true):
    diff=y_pred-y_true
    diff=tf.where(tf.math.abs(diff)<1,0.5*diff**2,tf.math.abs(diff)-0.5)
    return diff

def quad_loss(pre_quad,gt_quad):
    mask=tf.where(tf.reduce_sum(gt_quad,axis=-1)>0,1,0)
    quad_loss=tf.reduce_sum(smooth_l1_loss(pre_quad,gt_quad))/tf.cast(tf.reduce_sum(mask),dtype=tf.float32)
    return quad_loss