import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvLSTM(nn.Module):

    def __init__(self, input_channels=3, num_classes=2):
        super(ConvLSTM, self).__init__()

        self.conv1 = nn.Conv1d(input_channels, 32, kernel_size=5)
        self.pool = nn.MaxPool1d(2)

        self.lstm = nn.LSTM(
            input_size=32,
            hidden_size=64,
            batch_first=True
        )

        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):

        x = F.relu(self.conv1(x))
        x = self.pool(x)

        x = x.permute(0, 2, 1)

        lstm_out, _ = self.lstm(x)

        out = lstm_out[:, -1, :]

        out = self.fc(out)

        return out