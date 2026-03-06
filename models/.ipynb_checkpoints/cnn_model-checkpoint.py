import torch
import torch.nn as nn
import torch.nn.functional as F

class CNN1D(nn.Module):

    def __init__(self, input_channels=3, num_classes=2):
        super(CNN1D, self).__init__()

        self.conv1 = nn.Conv1d(input_channels, 32, kernel_size=5)
        self.pool = nn.MaxPool1d(2)

        self.conv2 = nn.Conv1d(32, 64, kernel_size=5)

        self.fc1 = nn.Linear(64 * 28, 64)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x):

        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))

        x = x.view(x.size(0), -1)

        x = F.relu(self.fc1(x))
        x = self.fc2(x)

        return x