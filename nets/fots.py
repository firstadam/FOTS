import tensorflow as tf
from tensorflow.keras import layers,Sequential
import numpy as np
from nets.east import EAST
from nets.dbnet import DBNet

class FOTS(tf.keras.Model):
    def __init__(self,d_bb,r_bb,is_train:bool=True):
        super().__init__()
        self.d_bb=d_bb
        if d_bb=='east':
            self.east=EAST(backbone='mobilenetv3')
        elif d_bb=='db':
            self.dbnet=DBNet(is_train=True)
    def call(self, inputs):
        if self.d_bb=='east':
            score_rbx,interface_layer=self.east(inputs)
        if self.d_bb=='db':
            score,thresh,binary,interface_layer=self.dbnet(inputs)
        return 