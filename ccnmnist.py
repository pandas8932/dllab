import tensorflow as tf
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

mnist=tf.keras.datasets.mnist
(x_train,y_train),(x_test,y_test)=mnist.load_data()

np.isnan(x_train).any()
np.isnan(x_test).any()

input_shape=(28,28,1)
x_train=x_train.reshape(x_train.shape[0],x_train.shape[1],x_train.shape[2],1)
x_train=x_train/255.0
x_test=x_test.reshape(x_test.shape[0],x_test.shape[1],x_test.shape[2],1)
x_test=x_test/255.0

y_train=tf.one_hot(y_train.astype(np.int32),depth=10)
y_test=tf.one_hot(y_test.astype(np.int32),depth=10)

plt.imshow(x_train[100][:,:,0])
print(y_train[100])

batch_size=64
num_classes=10
epochs=5

model=tf.keras.Sequential([
    tf.keras.layers.Conv2D(32,(5,5),padding='same',activation='relu',input_shape=input_shape),
    tf.keras.layers.Conv2D(32,(5,5),padding='same',activation='relu'),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Dropout(0.25),
    tf.keras.layers.Conv2D(64,(3,3),padding='same',activation='relu'),
    tf.keras.layers.Conv2D(64, (3,3), padding='same', activation='relu'),
    tf.keras.layers.MaxPooling2D(strides=(2,2)),
    tf.keras.layers.Dropout(0.25),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(64,activation='relu'),
    tf.keras.layers.Dropout(0.25),
    tf.keras.layers.Dense(num_classes,activation='softmax')    
    ])
model.compile(
    optimizer=tf.keras.optimizers.RMSprop(epsilon=1e-08),
    loss='categorical_crossentropy',
    metrics=['acc']
)

class myCallback(tf.keras.callbacks.Callback):
    def on_epoch_end(self,epoch,logs={}):
        if(logs.get('acc')>0.995):
            print("Reached 99.5% accuracy so cancelling training!")
            self.model.stop_training=True
            
callbacks=myCallback()   
history=model.fit(x_train,y_train,batch_size=batch_size,epochs=epochs,validation_split=0.1,
                  callbacks=[callbacks]         
                  )  

fig,ax=plt.subplots(2,1)
ax[0].plot(history.history["loss"],color='b',label="training loss")
ax[0].plot(history.history["val_loss"],color='r',label="validation loss")
legend=ax[0].legend(loc='best',shadow=True)

ax[1].plot(history.history['acc'],color='b',label="training accuracy")
ax[1].plot(history.history['val_acc'],color='r',label="validation accuracy")
legend=ax[1].legend(loc='best',shadow=True)

test_loss,test_acc=model.evaluate(x_test,y_test)
print("Test accuracy :",test_acc)

Y_pred=model.predict(x_test)
Y_pred_classes=np.argmax(Y_pred,axis=1)
Y_true=np.argmax(y_test,axis=1)
confusion_mtx=tf.math.confusion_matrix(Y_true,Y_pred_classes)

plt.figure(figsize=(10,8))
sns.heatmap(confusion_mtx,annot=True,fmt='g')