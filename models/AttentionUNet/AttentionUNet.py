from torch import nn
import torch.nn.functional as F
import math
from models.AttentionUNet.unet_modules import UnetConv3, UnetUp3, UnetGridGatingSignal3
from grid_attention_layer import GridAttentionBlock3D
from networks_other import init_weights

# class unet_grid_attention_3D(nn.Module):
class AttentionUNet(nn.Module):
    def __init__(
        self, 
        feature_scale=4, # 
        n_classes=21, # output classes
        is_deconv=True, # use ConvTranspose3d or upsampling
        in_channels=3, # input channels
        nonlocal_mode='concatenation', 
        attention_dsample=(2,2,2), 
        is_batchnorm=True # whatever use batch normalization
    ):
        super(AttentionUNet, self).__init__()
        self.is_deconv = is_deconv
        self.in_channels = in_channels
        self.is_batchnorm = is_batchnorm
        self.feature_scale = feature_scale

        # define number of channels for the encoder convolution and decoder deconvolution
        filters = [
            int(x / self.feature_scale) 
            for x in [64, 128, 256, 512, 1024]
        ]

        # downsampling
        self.conv1 = UnetConv3(self.in_channels, filters[0], self.is_batchnorm)
        self.maxpool1 = nn.MaxPool3d(kernel_size=(2, 2, 1))

        self.conv2 = UnetConv3(filters[0], filters[1], self.is_batchnorm)
        self.maxpool2 = nn.MaxPool3d(kernel_size=(2, 2, 1))

        self.conv3 = UnetConv3(filters[1], filters[2], self.is_batchnorm)
        self.maxpool3 = nn.MaxPool3d(kernel_size=(2, 2, 1))

        self.conv4 = UnetConv3(filters[2], filters[3], self.is_batchnorm)
        self.maxpool4 = nn.MaxPool3d(kernel_size=(2, 2, 1))

        self.center = UnetConv3(filters[3], filters[4], self.is_batchnorm)
        self.gating = UnetGridGatingSignal3(filters[4], filters[3], kernel_size=(1, 1, 1), is_batchnorm=self.is_batchnorm)

        # attention blocks
        self.attentionblock2 = GridAttentionBlock3D(
            in_channels=filters[1], 
            gating_channels=filters[3],
            inter_channels=filters[1], 
            sub_sample_factor=attention_dsample, 
            mode=nonlocal_mode
        )
        self.attentionblock3 = GridAttentionBlock3D(in_channels=filters[2], gating_channels=filters[3], inter_channels=filters[2], sub_sample_factor=attention_dsample, mode=nonlocal_mode)
        self.attentionblock4 = GridAttentionBlock3D(in_channels=filters[3], gating_channels=filters[3], inter_channels=filters[3], sub_sample_factor=attention_dsample, mode=nonlocal_mode)

        # upsampling
        self.up_concat4 = UnetUp3(filters[4], filters[3], self.is_deconv, self.is_batchnorm)
        self.up_concat3 = UnetUp3(filters[3], filters[2], self.is_deconv, self.is_batchnorm)
        self.up_concat2 = UnetUp3(filters[2], filters[1], self.is_deconv, self.is_batchnorm)
        self.up_concat1 = UnetUp3(filters[1], filters[0], self.is_deconv, self.is_batchnorm)

        # final conv (without any concat)
        self.final = nn.Conv3d(filters[0], n_classes, 1)

        # initialise weights
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                init_weights(m, init_type='kaiming')
            elif isinstance(m, nn.BatchNorm3d):
                init_weights(m, init_type='kaiming')

    def _pad_to_multiple(self, x, divisor=16):
        """
        Pads with zeroes the last 3 dimensions of the input tensor to make them a multiple of 16.
        Default divisor is 16 since this is a 4 level UNet
        """
        h, w, d = x.shape[-3:]
        div_h, div_w, div_d = (divisor, divisor, divisor)

        # Calculate required padding to reach the next multiple
        pad_h = (div_h - h % div_h) % div_h
        pad_w = (div_w - w % div_w) % div_w
        pad_d = (div_d - d % div_d) % div_d

        # Skip padding if dimensions are already valid multiples
        if pad_h == 0 and pad_w == 0 and pad_d == 0:
            return x, None

        padding = (0, pad_d, 0, pad_w, 0, pad_h)
        padded_x = F.pad(x, padding, mode='constant', value=0)
        return padded_x, (h, w, d)

    def _crop_tensor(self, tensor, orig_size):
        """
        Crops a 5D tensor to the unpadded size at a given downsampling scale.
        """
        if orig_size is None:
            return tensor

        h, w, d = orig_size
        return tensor[:, :, :h, :w, :d]

    def _crop_attention(self, tensor, orig_size, scale_factor=1):
        """
        Crops attention tensor leaving untouched the last dimension
        """
        if orig_size is None:
            return tensor

        # h, w, d = [math.ceil(dim / scale_factor) for dim in orig_size]
        h, w = [math.ceil(dim / scale_factor) for dim in orig_size[:2]]
        d = orig_size[2]
        return tensor[:, :, :h, :w, :d]

    def _forward_unet(self, inputs):
        """
        Original Attention UNet forward pass without any form of cropping or padding.
        """
        # Feature Extraction
        conv1 = self.conv1(inputs)
        maxpool1 = self.maxpool1(conv1)

        conv2 = self.conv2(maxpool1)
        maxpool2 = self.maxpool2(conv2)

        conv3 = self.conv3(maxpool2)
        maxpool3 = self.maxpool3(conv3)

        conv4 = self.conv4(maxpool3)
        maxpool4 = self.maxpool4(conv4)

        # Gating Signal Generation
        center = self.center(maxpool4)
        gating = self.gating(center)

        # Attention Mechanism
        g_conv4, att4 = self.attentionblock4(conv4, gating)
        g_conv3, att3 = self.attentionblock3(conv3, gating)
        g_conv2, att2 = self.attentionblock2(conv2, gating)

        # Upscaling Part (Decoder)
        up4 = self.up_concat4(g_conv4, center)
        up3 = self.up_concat3(g_conv3, up4)
        up2 = self.up_concat2(g_conv2, up3)
        up1 = self.up_concat1(conv1, up2)

        final = self.final(up1)
        return final, (att4, att3, att2)

    def forward(self, x):
        # Pad input automatically
        x, orig_size = self._pad_to_multiple(x)

        out, (att4, att3, att2) = self._forward_unet(x)

        # Crop back to original spatial dimensions if padding was applied
        out = self._crop_tensor(out, orig_size)
        att4 = self._crop_attention(att4, orig_size, scale_factor=4)
        att3 = self._crop_attention(att3, orig_size, scale_factor=2)
        att2 = self._crop_attention(att2, orig_size, scale_factor=1)
        """
        if orig_size is not None:
            h, w, d = orig_size
            out = out[:, :, :h, :w, :d] # qui eventualmente sostituire con crop tensor

            att4 = self._crop_attention(att4, orig_size, scale_factor=4)
            att3 = self._crop_attention(att3, orig_size, scale_factor=2)
            att2 = self._crop_attention(att2, orig_size, scale_factor=1)
        """
        return out, (att4, att3, att2)