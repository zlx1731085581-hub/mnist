#导入必要的库
import torch
from torch import nn
from torch.utils.data import DataLoader
import torchvision
from model import MNISTModel
import matplotlib.pyplot as plt

#加载数据集

#训练集
train_data = torchvision.datasets.MNIST(root='./data',train=True,download=True,
                                        transform=torchvision.transforms.ToTensor()
                                        )
#测试集
test_data = torchvision.datasets.MNIST(root='./data',train=False,download=True,
                                        transform=torchvision.transforms.ToTensor()
                                        )
#定义数据加载器
train_dataloader = DataLoader(train_data,batch_size=64,shuffle=True)
test_dataloader = DataLoader(test_data,batch_size=64)

#定义模型
model = MNISTModel()

#定义损失函数
loss_fn = nn.CrossEntropyLoss()

#定义优化器
learning_rate = 1e-2
optimizer = torch.optim.SGD(model.parameters(),lr=learning_rate)

#训练模型
epochs = 10
total_train_step = 0

for i in range(epochs):
    print("-------第{}轮训练开始-------".format(i+1))
    model.train()
    for data in train_dataloader:
        imgs,targets = data
        outputs = model(imgs)
        loss = loss_fn(outputs,targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_train_step += 1
        if total_train_step % 100 == 0:
            print("训练次数：{},loss:{}".format(total_train_step,loss.item()))

    #测试模型
    model.eval()
    total_test_loss = 0
    total_accuracy = 0
    with torch.no_grad():
        for data in test_dataloader:
            imgs,targets = data
            outputs = model(imgs)
            loss = loss_fn(outputs,targets)
            total_test_loss += loss.item() * imgs.size(0)
            accuracy = (outputs.argmax(1) == targets).sum()
            total_accuracy += accuracy.item()
    
    print("整体测试集上的loss:{}".format(total_test_loss/len(test_data)))  
    print("整体测试集上的正确率:{}".format(total_accuracy/len(test_data)))

    #预测结果展示
    with torch.no_grad():
        imgs,targets = next(iter(test_dataloader))
        outputs = model(imgs)
        preds = outputs.argmax(1)
        fig,axes = plt.subplots(3,3,figsize=(10,10))
        for i,ax in enumerate(axes.flat):
            ax.imshow(imgs[i].squeeze(),cmap='gray')
            ax.set_title(f'True: {targets[i]}, Pred: {preds[i]}',
                        color='green' if targets[i] == preds[i] else 'red')
            ax.axis('off')
        plt.tight_layout()
        plt.savefig(f'epoch_{i+1}_results.png')
        plt.show(block=False)
        plt.pause(1)
        plt.close()

#保存模型
torch.save(model,'mnist_model.pth')