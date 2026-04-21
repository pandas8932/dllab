
#not 
w,b=0,0

def activation(x):
    return 1 if x>=0 else 0

def trainperceptron(inputs,desired_outputs,lr,epochs):
    global w,b
    
    for epoch in range(epochs):
        print("Epoch ",epoch+1)
        
        for i in range(len(inputs)):
            A=inputs[i]
            target=desired_outputs[i]
            
            net=w*A+b
            output=activation(net)
            
            error=target-output
            
            w=w+A*lr*error
            b=b+lr*error
            
        print("weight w: ",w,"and bias:",b)
        print()

inputs=[0,1]
outputs=[1,0]

trainperceptron(inputs,outputs,0.1,5)

print("NOT Gate")
print("--------")
print(" A  Output ")

for A in inputs:
    net=w*A+b
    out=activation(net)
    
    print(A,"->",out)


#or , and , nand , nor
w1, w2, b = 0, 0, 0

def activation(x):
    return 1 if x >= 0 else 0

def trainperceptron(inputs, desired_outputs, lr, epochs):
    global w1, w2, b
    
    for epoch in range(epochs):
        print("Epoch", epoch+1)
        
        for i in range(len(inputs)):
            A, B = inputs[i]
            target = desired_outputs[i]
            
            net = w1*A + w2*B + b
            output = activation(net)
            
            error = target - output
            
            w1 = w1 + A * lr * error
            w2 = w2 + B * lr * error
            b  = b + lr * error
        
        print("Weights w1:", w1, "Weights w2:", w2, "Bias:", b)
        print()

inputs = [(0,0),(0,1),(1,0),(1,1)]
outputs = [0,0,0,1]

trainperceptron(inputs, outputs, 0.1, 5)

print("\nFinal AND Gate Results")
print("----------------------")
print("A B  Output")

for A,B in inputs:
    net = w1*A + w2*B + b
    out = activation(net)
    print(A, B, "->", out)


#xor
import numpy as np

# training data
X = np.array([[0,0],[0,1],[1,0],[1,1]])

# NAND gate outputs
y = np.array([1,1,1,0])

# initialize weights and bias
w = np.zeros(2)
b = 0
lr = 0.1

# training
for epoch in range(10):

    for i in range(len(X)):

        s = np.dot(X[i], w) + b

        if s >= 0:
            o = 1
        else:
            o = 0

        error = y[i] - o

        w = w + lr * error * X[i]
        b = b + lr * error


# NAND function using trained weights
def nand_gate(a,b):
    
    s = np.dot([a,b], w) + b
    
    if s >= 0:
        return 1
    else:
        return 0


print("XOR using NAND gates")

for i in X:

    A = i[0]
    B = i[1]

    N1 = nand_gate(A,B)
    N2 = nand_gate(A,N1)
    N3 = nand_gate(B,N1)

    XOR = nand_gate(N2,N3)

    print(i,"->",XOR)