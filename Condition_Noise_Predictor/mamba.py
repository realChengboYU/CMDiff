import torch
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import to_2tuple, trunc_normal_
from einops import rearrange
import numbers
from Condition_Noise_Predictor.mamba_base.mamba_simple import Mamba
import torch
from Condition_Noise_Predictor.channel_attention import split_features_by_importance


def L1_norm(source_en_a, source_en_b):
    result = []
    narry_a = source_en_a
    narry_b = source_en_b

    dimension = source_en_a.shape

    # caculate L1-norm
    temp_abs_a = torch.abs(narry_a)
    temp_abs_b = torch.abs(narry_b)
    _l1_a = torch.sum(temp_abs_a, dim=1)
    _l1_b = torch.sum(temp_abs_b, dim=1)

    _l1_a = torch.sum(_l1_a, dim=0)
    _l1_b = torch.sum(_l1_b, dim=0)
    with torch.no_grad():
        l1_a = _l1_a.detach()
        l1_b = _l1_b.detach()

    # caculate the map for source images
    mask_value = l1_a + l1_b
    # print("mask_value 的size",mask_value.size())

    mask_sign_a = l1_a / mask_value
    mask_sign_b = l1_b / mask_value

    array_MASK_a = mask_sign_a
    array_MASK_b = mask_sign_b
    # print("array_MASK_b 的size",array_MASK_b.size())
    for i in range(dimension[0]):
        for j in range(dimension[1]):
            temp_matrix = array_MASK_a * narry_a[i, j, :, :] + array_MASK_b * narry_b[i, j, :, :]
            # print("temp_matrix 的size",temp_matrix.size())
            result.append(temp_matrix)

    result = torch.stack(result, dim=-1)

    result = result.reshape((dimension[0], dimension[1], dimension[2], dimension[3]))

    return result


def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')


def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)


class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight


class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type == 'BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        if len(x.shape) == 4:
            h, w = x.shape[-2:]
            return to_4d(self.body(to_3d(x)), h, w)
        else:
            return self.body(x)


class PatchEmbed(nn.Module):
    '''
    写三个不同角度的
    '''

    def __init__(self, embed_dim, norm_layer=None, type=1):
        super().__init__()
        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None
        self.type = type

    def forward(self, x):
        if self.type ==1:
            x = x.flatten(2).transpose(1, 2)  # B Ph*Pw C 先展平，然后交换，进入mamba的是中间的两个
            if self.norm is not None:
                x = self.norm(x)
            return x
        elif self.type ==2:
            x = x.transpose(1,3)   #b0,c1,w2,h3输入 b,h,w,c
            x = x.flatten(2).transpose(1, 2)  # B wc h
            return x
        elif self.type ==3:
            x = x.transpose(1,2) # b,w,c,h
            x = x.flatten(2).transpose(1, 2)  # B ch w
            return x




class PatchUnEmbed(nn.Module):

    def __init__(self, embed_dim, norm_layer=None):
        super().__init__()
        self.embed_dim = embed_dim
        self.type = type

    def forward(self, x, x_size):
        B, HW, C = x.shape
        x = x.transpose(1, 2).view(B, self.embed_dim, x_size[0], x_size[1])  # B Ph*Pw C
        return x


# class SingleMambaBlock(nn.Module):
#     def __init__(self, dim, norm_layer=nn.LayerNorm, patch_norm=True, ):
#         super(SingleMambaBlock, self).__init__()
#         self.encoder = Mamba(dim, bimamba_type=None)
#         self.norm = LayerNorm(dim, 'with_bias')
#         self.patch_norm = patch_norm
#         self.patch_embed = PatchEmbed(
#             img_size=128, patch_size=1, in_chans=dim, embed_dim=dim,
#             norm_layer=norm_layer if self.patch_norm else None)
#         self.patch_unembed = PatchUnEmbed(
#             img_size=128, patch_size=1, in_chans=dim, embed_dim=dim,
#             norm_layer=norm_layer if self.patch_norm else None)
#         # self.PatchEmbe=PatchEmbed(patch_size=4, stride=4,in_chans=dim, embed_dim=dim*16)
#
#     def forward(self, ipt):
#         _, _, h, w = ipt.shape
#         residual = ipt
#         residual = self.patch_embed(residual)
#         # print(residual.size())
#         x = self.norm(residual)
#         out = self.encoder(x)
#         out = self.patch_unembed(out, (h, w))
#         return out


class SingleMambaBlock(nn.Module):
    '''
    第二个是2c，第三个是hc
    '''
    def __init__(self, dim, norm_layer=nn.LayerNorm, patch_norm=True, ):
        super(SingleMambaBlock, self).__init__()
        #--------2h, 2w
        self.encoder1 = Mamba(dim // 2, bimamba_type=None)
        self.encoder2 = Mamba(1, bimamba_type=None)
        self.encoder3 = Mamba(1, bimamba_type=None)
        self.norm = LayerNorm(dim // 2, 'with_bias')
        self.patch_norm = patch_norm
        self.patch_embed1 = PatchEmbed(embed_dim=dim // 2,
            norm_layer=norm_layer if self.patch_norm else None, type=1)
        self.patch_embed2 = PatchEmbed(embed_dim=dim // 2,
                                       norm_layer=norm_layer if self.patch_norm else None, type=2)
        self.patch_embed3 = PatchEmbed(embed_dim=dim // 2,
                                       norm_layer=norm_layer if self.patch_norm else None, type=3)
        self.patch_unembed = PatchUnEmbed(embed_dim=dim // 2,
            norm_layer=norm_layer if self.patch_norm else None)
        self.dim = dim

        self.rechannel = nn.Conv2d(in_channels=int(dim //2)*3, out_channels=int(dim //2), kernel_size=1, stride=1, padding=0)

    def forward(self, ipt):
        #-----------需要把特征分离了，前top_k个输入到mamba，后面的不输入---------#
        x1, x2 = split_features_by_importance(ipt, top_k=int(self.dim // 2))

        _, _, h, w = x2.shape

        #----这部分是mamba处理的-------#
        residual = x1
        #-------------开始过不同的mamba块
        residual1 = self.patch_embed1(residual)
        residual2 = self.patch_embed2(residual) #b,?,h
        residual3 = self.patch_embed3(residual) #b,?,w
        residual1 = self.norm(residual1)

        out1 = self.encoder1(residual1)
        out2 = torch.ones_like(residual2) #
        out3 = torch.ones_like(residual3)
        for i in range(w-1):
            out2[:,:,i:i+1] = self.encoder2(residual2[:,:,i:i+1])
        for i in range(h-1):
            #print(residual3[:,:,i:i+1].shape, residual3.shape, i)
            out3[:,:,i:i+1] = self.encoder3(residual3[:,:,i:i+1])


        out1 = self.patch_unembed(out1, (h, w))
        out2 = self.patch_unembed(out2, (h, w))
        out3 = self.patch_unembed(out3, (h, w))
        out = self.rechannel(torch.cat([out1, out2, out3], dim=1))
        #-------------然后把两部分合并了
        return torch.cat([out, x2],dim=1)

if __name__ == '__main__':
    x = torch.randn(2,64,64,64).cuda()
    model = SingleMambaBlock(dim=64).cuda()
    print(model(x).shape)
    # x = torch.randn(2, 2048, 1).cuda()
    # model = Mamba(1,bimamba_type=None).cuda()
    # print(model(x).shape)