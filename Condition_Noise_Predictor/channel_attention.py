import torch
import torch.nn.functional as F

#------------计算通道重要程度------------#
def compute_channel_importance(features):
    '''
    输入特征，输出长度c向量
    :param features:
    :return:
    '''
    importance = features.mean(dim=(0, 2, 3))  # shape: (c,)

    return importance

#-----把特征分出来,x1输入mamba，x2当残差-----------#
def split_features_by_importance(features, top_k):
    # features: shape (b, c, w, h)
    b, c, w, h = features.shape

    # Compute channel importance
    importance = compute_channel_importance(features)  # shape: (c,)

    # Sort channels by importance
    _, sorted_indices = torch.sort(importance, descending=True)  # shape: (c,)

    # Select top_k channels for feature1
    top_indices = sorted_indices[:top_k]  # shape: (top_k,)
    # Select remaining channels for feature2
    remaining_indices = sorted_indices[top_k:]  # shape: (c-top_k,)

    # Split features
    feature1 = features[:, top_indices, :, :]  # shape: (b, top_k, w, h)
    feature2 = features[:, remaining_indices, :, :]  # shape: (b, c-top_k, w, h)

    return feature1, feature2

if __name__ == '__main__':
    x = torch.randn(2,64,16,16).cuda()
    x1, x2 = split_features_by_importance(x, 10)
    print(x1.shape, x2.shape)