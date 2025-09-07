import tensorflow_addons as tfa
import tensorflow as tf
import os

os.environ['CUDA_VISIBLE_DEVICES']='-1'
a=tf.constant([[[[1,2,3],[1,4,5]],[[4,5,6],[7,8,9]]]])
# print(a[0,0,1,:])

class test(tf.keras.Model):
    def __init__(self):
        super().__init__()
        self.b=tf.constant([1,2,3,4,5])
        self.t=[0.31,0.21,12,0.03,0.76,56,0,0]
    def call(self, inputs, training=None, mask=None):
        for i in range(b.shape[0]):
            for j in range(tf.shape(b)[0]):
                pass
        
        return tfa.image.transform(inputs,self.t)

if __name__ == "__main__":
    t=test()
    tf.saved_model.save(t,'./test_pb')
