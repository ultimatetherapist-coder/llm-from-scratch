import math

def gelu(x):
    gelu = x/2*(1 + math.tanh(math.sqrt(2/math.pi)*(x + 0.044715*x**3)))
    return gelu

print(gelu(-2))
print(gelu(0))
print(gelu(2))