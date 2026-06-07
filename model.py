#导入必要的库
import torch
from torch import nn

#定义模型
class MNISTModel(nn.Module):
    
    #初始化模型
    def __init__(self):
        super(MNISTModel,self).__init__()
        
        #定义模型结构
        self.model = nn.Sequential(
            nn.Conv2d(1,32,5,1,2),
            nn.MaxPool2d(2),
            nn.Conv2d(32,64,5,1,2),
            nn.MaxPool2d(2),
            nn.Conv2d(64,64,5,1,2),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64*3*3,64),
            nn.Linear(64,10)
        )

    #定义前向传播    
    def forward(self,x):
        return self.model(x)
    
    #测试模型
if __name__ == "__main__":
    model = MNISTModel()
    x = torch.randn(64,1,28,28)
    print(model(x).shape)