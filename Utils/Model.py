import torch
from torch import nn
from transformers import AutoTokenizer,AutoModel
import torch.nn.functional as F

def tokenizing(tokenizer, dt_bat, maxtoken, device):
    return tokenizer(
        dt_bat, 
        max_length=maxtoken, 
        padding=True, 
        truncation=True, 
        return_tensors='pt'
    ).to(device)

class Residual_Block(nn.Module):
    def __init__(self, Input_Dim, HiddenDim):
        super(Residual_Block, self).__init__()
        self.block = nn.Sequential(
            nn.Linear(Input_Dim, HiddenDim),
            nn.ReLU(),
            nn.Linear(HiddenDim, Input_Dim)
        )
        self.Final_Norm=nn.LayerNorm(Input_Dim)

    def forward(self, x):
        return self.Final_Norm(self.block(x)+x)

# class BaseModel(nn.Module):
#     def __init__(
#             self,
#             EncoderPath,
#             Device,
#             HiddenDim,
#             UseText,
#             UseField,
#             FrozenLayer,
#             FieldNum,
#             Lambda1,
#             Lambda2
#             ):
#         super(BaseModel, self).__init__()

#         self.UseText = UseText
#         self.UseField = UseField

#         assert self.UseText or self.UseField, "Text和Field必须有一项被使用"

#         self.Lambda1=Lambda1
#         self.Lambda2=Lambda2

#         self.Device=Device
#         self.tokenizer=AutoTokenizer.from_pretrained(EncoderPath)
#         self.Encoder=AutoModel.from_pretrained(EncoderPath)
#         self.MaxToken=self.Encoder.config.max_position_embeddings
#         self.EmbedDim=self.Encoder.config.hidden_size

#         # 冻结参数
#         for p in self.Encoder.embeddings.parameters():
#             p.requires_grad = False

#         for layer in self.Encoder.encoder.layer[:FrozenLayer]:
#             for p in layer.parameters():
#                 p.requires_grad = False

#         self.fc1 = nn.Sequential(
#             nn.Linear(FieldNum, self.EmbedDim),
#             nn.ReLU()
#             )
        
#         self.block1=Residual_Block(self.EmbedDim, HiddenDim)
#         self.block2=Residual_Block(self.EmbedDim, HiddenDim)
#         self.block3=Residual_Block(self.EmbedDim, HiddenDim)

#         self.block4=Residual_Block(self.EmbedDim, HiddenDim)
#         self.block5=Residual_Block(self.EmbedDim, HiddenDim)

#         self.get_distance1 = nn.Sequential(
#             Residual_Block(self.EmbedDim, HiddenDim),
#             Residual_Block(self.EmbedDim, HiddenDim),
#             nn.Linear(self.EmbedDim, 1),
#             nn.Sigmoid()
#             )
        
#         self.get_distance2 = nn.Sequential(
#             Residual_Block(self.EmbedDim, HiddenDim),
#             Residual_Block(self.EmbedDim, HiddenDim),
#             nn.Linear(self.EmbedDim, 1),
#             nn.Sigmoid()
#             )
        
#         self.loss_distance = nn.MSELoss()

#     def main_process(self, *batch_dt):
#         # 特征向量构建
#         if self.UseText:
#             inputs=tokenizing(self.tokenizer, batch_dt[0], self.MaxToken, self.Device)
#             logits_text = self.block1(self.Encoder(**inputs).last_hidden_state[:,0,:])
#         if self.UseField:
#             ref_subfield_vec = batch_dt[1].to(self.Device)
#             logits_field = self.block2(self.fc1(ref_subfield_vec))
        
#         if self.UseText and self.UseField:
#             logits_total = self.block3(logits_text+logits_field) # [B, EmbedDim]
#         elif self.UseText:
#             logits_total = self.block3(logits_text) # [B, EmbedDim]
#         else:
#             logits_total = self.block3(logits_field) # [B, EmbedDim]

#         distances_pred1 = self.get_distance1(logits_total).squeeze(1) # [B]
#         distances_pred2 = self.get_distance2(logits_total).squeeze(1) # [B]
        
#         return distances_pred1,distances_pred2
    
#     def forward(self, *batch_dt):
#         distances1 = batch_dt[-1].to(torch.float32).to(self.Device)
#         distances2 = batch_dt[-2].to(torch.float32).to(self.Device)

#         distances_pred1,distances_pred2 = self.main_process(*batch_dt)

#         loss1 =self.loss_distance(distances_pred1, distances1)
#         loss2 =self.loss_distance(distances_pred2, distances2)

#         return self.Lambda1*loss1+self.Lambda2*loss2
    
#     def test(self, *batch_dt):
#         distances_pred1,distances_pred2 = self.main_process(*batch_dt)

#         return distances_pred1,distances_pred2

class BaseModel_V2(nn.Module):
    def __init__(
            self,
            EncoderPath,
            Device,
            HiddenDim,
            UseText,
            UseField,
            UseYear,
            UseBib,
            FieldNum,
            YearNum,
            BibNum,
            Lambda1,
            Lambda2
            ):
        super(BaseModel_V2, self).__init__()

        self.UseText = UseText
        self.UseField = UseField
        self.UseYear = UseYear
        self.UseBib = UseBib
        self.CNum = self.UseText+self.UseField+self.UseYear+self.UseBib
        self.FieldNum = FieldNum
        self.YearNum=YearNum
        self.BibNum=BibNum

        assert self.UseText or self.UseField or self.UseYear or self.UseBib, "必须有一项输入数据被使用！"

        self.Lambda1=Lambda1
        self.Lambda2=Lambda2

        self.Device=Device
        self.tokenizer=AutoTokenizer.from_pretrained(EncoderPath)
        self.Encoder=AutoModel.from_pretrained(EncoderPath)
        self.MaxToken=self.Encoder.config.max_position_embeddings
        self.EmbedDim=self.Encoder.config.hidden_size

        # 冻结参数
        for p in self.Encoder.parameters():
            p.requires_grad = False
        
        self.text_block=nn.Sequential(
            Residual_Block(self.EmbedDim, HiddenDim)
            )
        
        self.field_embedding = nn.Embedding(FieldNum, self.EmbedDim)
        self.field_block = nn.Sequential(
                nn.Linear(self.EmbedDim*2,self.EmbedDim),
                nn.ReLU(),
                Residual_Block(self.EmbedDim, HiddenDim)
            )
        
        self.year_embedding = nn.Embedding(YearNum, self.EmbedDim)
        self.year_block = nn.Sequential(
                Residual_Block(self.EmbedDim, HiddenDim)
            )

        self.bib_block = nn.Sequential(
                nn.Linear(BibNum, self.EmbedDim),
                Residual_Block(self.EmbedDim, HiddenDim),
                Residual_Block(self.EmbedDim, HiddenDim)
            )
        
        self.get_distance1 = nn.Sequential(
            nn.Linear(self.CNum*self.EmbedDim, self.EmbedDim),
            nn.ReLU(),
            Residual_Block(self.EmbedDim, HiddenDim),
            Residual_Block(self.EmbedDim, HiddenDim),
            nn.Linear(self.EmbedDim, 1),
            nn.Sigmoid()
            )
        
        self.get_distance2 = nn.Sequential(
            nn.Linear(self.CNum*self.EmbedDim, self.EmbedDim),
            nn.ReLU(),
            Residual_Block(self.EmbedDim, HiddenDim),
            Residual_Block(self.EmbedDim, HiddenDim),
            nn.Linear(self.EmbedDim, 1),
            nn.Sigmoid()
            )
        
        self.loss_distance = nn.MSELoss()

    def main_process(self, *batch_dt):
        logits_total = []
        # 文本向量构建
        if self.UseText:
            inputs=tokenizing(self.tokenizer, batch_dt[2], self.MaxToken, self.Device)
            logits_text = self.text_block(self.Encoder(**inputs).last_hidden_state[:,0,:])
            logits_total.append(logits_text)

        # 领域向量
        if self.UseField:
            ref_subfield_vec = batch_dt[3].to(self.Device) # [B, FieldNum]
            field = batch_dt[4].to(self.Device) # [B]
            logits_field = self.field_block(
                torch.concat(
                    [self.field_embedding(field), 
                    ref_subfield_vec @ self.field_embedding.weight],
                    dim=-1
                    )
                )
            logits_total.append(logits_field)
        
        if self.UseYear:
            year = batch_dt[5].to(self.Device) # [B]
            logits_year = self.year_block(self.year_embedding(year))
            logits_total.append(logits_year)

        if self.UseBib:
            bib = batch_dt[6].to(self.Device, dtype=torch.float32) # [B, ]
            logits_bib = self.bib_block(bib)
            logits_total.append(logits_bib)

        logits_total = torch.concat(logits_total, dim=-1)

        distances_pred1 = self.get_distance1(logits_total).squeeze(1) # [B]
        distances_pred2 = self.get_distance2(logits_total).squeeze(1) # [B]
        
        return distances_pred1,distances_pred2
    
    def forward(self, *batch_dt):
        distances1 = batch_dt[0].to(torch.float32).to(self.Device)
        distances2 = batch_dt[1].to(torch.float32).to(self.Device)

        distances_pred1,distances_pred2 = self.main_process(*batch_dt)

        loss1 =self.loss_distance(distances_pred1, distances1)
        loss2 =self.loss_distance(distances_pred2, distances2)

        return self.Lambda1*loss1+self.Lambda2*loss2
    
    def test(self, *batch_dt):
        distances_pred1,distances_pred2 = self.main_process(*batch_dt)

        return distances_pred1,distances_pred2




# class BaseModel_V3(nn.Module):
#     def __init__(
#             self,
#             EncoderPath,
#             Device,
#             HiddenDim,
#             UseText,
#             UseField,
#             UseYear,
#             UseBib,
#             FieldNum,
#             YearNum,
#             BibNum,
#             ClassNum1,
#             ClassNum2,
#             Lambda1,
#             Lambda2
#             ):
#         super(BaseModel_V3, self).__init__()

#         self.UseText = UseText
#         self.UseField = UseField
#         self.UseYear = UseYear
#         self.UseBib = UseBib
#         self.CNum = self.UseText+self.UseField+self.UseYear+self.UseBib
#         self.FieldNum = FieldNum
#         self.YearNum=YearNum
#         self.BibNum=BibNum

#         assert self.UseText or self.UseField or self.UseYear or self.UseBib, "必须有一项输入数据被使用！"

#         self.ClassNum1=ClassNum1
#         self.ClassNum2=ClassNum2
#         self.Lambda1=Lambda1
#         self.Lambda2=Lambda2

#         self.Device=Device
#         self.tokenizer=AutoTokenizer.from_pretrained(EncoderPath)
#         self.Encoder=AutoModel.from_pretrained(EncoderPath)
#         self.MaxToken=self.Encoder.config.max_position_embeddings
#         self.EmbedDim=self.Encoder.config.hidden_size

#         # 冻结参数
#         for p in self.Encoder.parameters():
#             p.requires_grad = False
        
#         self.text_block=nn.Sequential(
#             Residual_Block(self.EmbedDim, HiddenDim)
#             )
        
#         self.field_embedding = nn.Embedding(FieldNum, self.EmbedDim)
#         self.field_block = nn.Sequential(
#                 nn.Linear(self.EmbedDim*2,self.EmbedDim),
#                 nn.ReLU(),
#                 Residual_Block(self.EmbedDim, HiddenDim)
#             )
        
#         self.year_embedding = nn.Embedding(YearNum, self.EmbedDim)
#         self.year_block = nn.Sequential(
#                 Residual_Block(self.EmbedDim, HiddenDim)
#             )

#         self.bib_block = nn.Sequential(
#                 nn.Linear(BibNum, self.EmbedDim),
#                 Residual_Block(self.EmbedDim, HiddenDim),
#                 Residual_Block(self.EmbedDim, HiddenDim)
#             )
        
#         self.get_distance1 = nn.Sequential(
#             nn.Linear(self.CNum*self.EmbedDim, self.EmbedDim),
#             nn.ReLU(),
#             Residual_Block(self.EmbedDim, HiddenDim),
#             Residual_Block(self.EmbedDim, HiddenDim),
#             nn.Linear(self.EmbedDim, ClassNum1)
#             )
        
#         self.get_distance2 = nn.Sequential(
#             nn.Linear(self.CNum*self.EmbedDim, self.EmbedDim),
#             nn.ReLU(),
#             Residual_Block(self.EmbedDim, HiddenDim),
#             Residual_Block(self.EmbedDim, HiddenDim),
#             nn.Linear(self.EmbedDim, ClassNum2)
#             )
        
#         self.loss_fc = nn.CrossEntropyLoss()

#     def main_process(self, *batch_dt):
#         logits_total = []
#         # 文本向量构建
#         if self.UseText:
#             inputs=tokenizing(self.tokenizer, batch_dt[2], self.MaxToken, self.Device)
#             logits_text = self.text_block(self.Encoder(**inputs).last_hidden_state[:,0,:])
#             logits_total.append(logits_text)

#         # 领域向量
#         if self.UseField:
#             ref_subfield_vec = batch_dt[3].to(self.Device) # [B, FieldNum]
#             field = batch_dt[4].to(self.Device) # [B]
#             logits_field = self.field_block(
#                 torch.concat(
#                     [self.field_embedding(field), 
#                     ref_subfield_vec @ self.field_embedding.weight],
#                     dim=-1
#                     )
#                 )
#             logits_total.append(logits_field)
        
#         if self.UseYear:
#             year = batch_dt[5].to(self.Device) # [B]
#             logits_year = self.year_block(self.year_embedding(year))
#             logits_total.append(logits_year)

#         if self.UseBib:
#             bib = batch_dt[6].to(self.Device, dtype=torch.float32) # [B, ]
#             logits_bib = self.bib_block(bib)
#             logits_total.append(logits_bib)

#         logits_total = torch.concat(logits_total, dim=-1)

#         distances_pred1 = self.get_distance1(logits_total) # [B]
#         distances_pred2 = self.get_distance2(logits_total) # [B]
        
#         return distances_pred1,distances_pred2
    
#     def cal_ordered_loss(self, distances_pred, distances, ClassNum):
#         margin = 0.1
#         # loss3 关于有序分类损失
#         # 第一步，拿到每个batch的label下标对应的分数值
#         ts1 = distances_pred.gather(-1, distances.unsqueeze(-1)) # [B, 1]
#         # 第二步，拿logits_for_classifier_final和这个分数值相减，并加上margin
#         ts2 = distances_pred - ts1.detach() + margin # [B, C]
#         # 第三步，排除掉所有小于0的值不计算梯度
#         ts3 = torch.relu(ts2) # [B, C]
#         # 生成权重矩阵，距离目标节点越远，权重越大
#         class_ids = torch.arange(ClassNum, device=self.Device)
#         weights = (class_ids.unsqueeze(0) - distances.unsqueeze(-1)).abs()* 0.1

#         loss = (ts3 * weights).mean(dim=0).sum()

#         return loss
    
#     def forward(self, *batch_dt):
#         distances1 = batch_dt[0].to(self.Device)
#         distances2 = batch_dt[1].to(self.Device)

#         distances_pred1,distances_pred2 = self.main_process(*batch_dt)

#         loss1 = self.loss_fc(distances_pred1, distances1)
#         loss2 = self.loss_fc(distances_pred2, distances2)

#         # loss3 = self.cal_ordered_loss(distances_pred1, distances1, self.ClassNum1)
#         # loss4 = self.cal_ordered_loss(distances_pred2, distances2, self.ClassNum2)

#         return self.Lambda1*loss1+self.Lambda2*loss2
    
#     def test(self, *batch_dt):
#         distances_pred1,distances_pred2 = self.main_process(*batch_dt)

#         return torch.argmax(distances_pred1,dim=-1),torch.argmax(distances_pred2,dim=-1)


# class BaseModel_V5(nn.Module):
#     MODIFICATIONS = """
#     BaseModel_V5 modifications over BaseModel_V2:
#     1. Uses a lighter gated multimodal fusion block instead of direct concatenation to reduce overfitting on smaller samples.
#     2. Uses CLS pooling plus masked mean pooling for text, then fuses them with a learnable gate.
#     3. Projects field/year/bib features into the same latent space with LayerNorm before fusion.
#     4. Builds both a gated weighted-sum representation and a concatenated representation, then combines them in a shared residual trunk.
#     5. Uses MSE + 0.1 * SmoothL1 as the regression loss for slightly better robustness to noisy targets.
#     """
#     def __init__(
#             self,
#             EncoderPath,
#             Device,
#             HiddenDim,
#             UseText,
#             UseField,
#             UseYear,
#             UseBib,
#             FieldNum,
#             YearNum,
#             BibNum,
#             Lambda1,
#             Lambda2
#             ):
#         super(BaseModel_V5, self).__init__()

#         self.UseText = UseText
#         self.UseField = UseField
#         self.UseYear = UseYear
#         self.UseBib = UseBib
#         self.CNum = self.UseText + self.UseField + self.UseYear + self.UseBib

#         assert self.CNum > 0, "At least one input modality must be enabled."

#         self.Lambda1 = Lambda1
#         self.Lambda2 = Lambda2
#         self.Device = Device

#         self.tokenizer = AutoTokenizer.from_pretrained(EncoderPath)
#         self.Encoder = AutoModel.from_pretrained(EncoderPath)
#         self.MaxToken = self.Encoder.config.max_position_embeddings
#         self.EmbedDim = self.Encoder.config.hidden_size

#         for p in self.Encoder.parameters():
#             p.requires_grad = False

#         self.dropout = nn.Dropout(0.1)
#         self.text_gate = nn.Linear(self.EmbedDim * 2, 1)

#         self.text_block = nn.Sequential(
#             nn.LayerNorm(self.EmbedDim),
#             nn.Linear(self.EmbedDim, self.EmbedDim),
#             nn.GELU(),
#             Residual_Block(self.EmbedDim, HiddenDim)
#         )

#         self.field_embedding = nn.Embedding(FieldNum, self.EmbedDim)
#         self.field_block = nn.Sequential(
#             nn.LayerNorm(self.EmbedDim * 2),
#             nn.Linear(self.EmbedDim * 2, self.EmbedDim),
#             nn.GELU(),
#             Residual_Block(self.EmbedDim, HiddenDim)
#         )

#         self.year_embedding = nn.Embedding(YearNum, self.EmbedDim)
#         self.year_block = nn.Sequential(
#             nn.LayerNorm(self.EmbedDim),
#             nn.Linear(self.EmbedDim, self.EmbedDim),
#             nn.GELU(),
#             Residual_Block(self.EmbedDim, HiddenDim)
#         )

#         self.bib_block = nn.Sequential(
#             nn.LayerNorm(BibNum),
#             nn.Linear(BibNum, self.EmbedDim),
#             nn.GELU(),
#             Residual_Block(self.EmbedDim, HiddenDim)
#         )

#         self.modality_gate = nn.Sequential(
#             nn.Linear(self.EmbedDim, self.EmbedDim // 4),
#             nn.GELU(),
#             nn.Linear(self.EmbedDim // 4, 1)
#         )

#         self.concat_proj = nn.Sequential(
#             nn.LayerNorm(self.CNum * self.EmbedDim),
#             nn.Linear(self.CNum * self.EmbedDim, self.EmbedDim),
#             nn.GELU()
#         )

#         self.shared_block = nn.Sequential(
#             nn.Linear(self.EmbedDim * 2, self.EmbedDim),
#             nn.GELU(),
#             Residual_Block(self.EmbedDim, HiddenDim),
#             Residual_Block(self.EmbedDim, HiddenDim),
#             nn.Dropout(0.1)
#         )

#         self.get_distance1 = nn.Sequential(
#             nn.Linear(self.EmbedDim, self.EmbedDim // 2),
#             nn.GELU(),
#             nn.Linear(self.EmbedDim // 2, 1),
#             nn.Sigmoid()
#         )

#         self.get_distance2 = nn.Sequential(
#             nn.Linear(self.EmbedDim, self.EmbedDim // 2),
#             nn.GELU(),
#             nn.Linear(self.EmbedDim // 2, 1),
#             nn.Sigmoid()
#         )

#         self.loss_mse = nn.MSELoss()
#         self.loss_smooth_l1 = nn.SmoothL1Loss(beta=0.05)

#     def _encode_text(self, text_batch):
#         inputs = tokenizing(self.tokenizer, text_batch, self.MaxToken, self.Device)
#         hidden = self.Encoder(**inputs).last_hidden_state
#         cls_feature = hidden[:, 0, :]
#         mask = inputs['attention_mask'].unsqueeze(-1)
#         mean_feature = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
#         gate = torch.sigmoid(self.text_gate(torch.concat([cls_feature, mean_feature], dim=-1)))
#         text_feature = gate * cls_feature + (1 - gate) * mean_feature
#         return self.text_block(self.dropout(text_feature))

#     def _encode_field(self, ref_subfield_vec, field):
#         ref_subfield_vec = F.normalize(ref_subfield_vec.to(self.Device, dtype=torch.float32), p=2, dim=-1)
#         field = field.to(self.Device)
#         feature = torch.concat(
#             [self.field_embedding(field), ref_subfield_vec @ self.field_embedding.weight],
#             dim=-1
#         )
#         return self.field_block(self.dropout(feature))

#     def _encode_year(self, year):
#         year = year.to(self.Device)
#         return self.year_block(self.dropout(self.year_embedding(year)))

#     def _encode_bib(self, bib):
#         bib = bib.to(self.Device, dtype=torch.float32)
#         return self.bib_block(self.dropout(bib))

#     def main_process(self, *batch_dt):
#         modality_features = []

#         if self.UseText:
#             modality_features.append(self._encode_text(batch_dt[2]))
#         if self.UseField:
#             modality_features.append(self._encode_field(batch_dt[3], batch_dt[4]))
#         if self.UseYear:
#             modality_features.append(self._encode_year(batch_dt[5]))
#         if self.UseBib:
#             modality_features.append(self._encode_bib(batch_dt[6]))

#         modality_tensor = torch.stack(modality_features, dim=1)
#         modality_scores = self.modality_gate(modality_tensor).squeeze(-1)
#         modality_weights = torch.softmax(modality_scores, dim=1).unsqueeze(-1)
#         gated_sum = (modality_tensor * modality_weights).sum(dim=1)

#         concat_feature = self.concat_proj(modality_tensor.reshape(modality_tensor.shape[0], -1))
#         shared_feature = self.shared_block(torch.concat([gated_sum, concat_feature], dim=-1))

#         distances_pred1 = self.get_distance1(shared_feature).squeeze(1)
#         distances_pred2 = self.get_distance2(shared_feature).squeeze(1)

#         return distances_pred1, distances_pred2

#     def _loss_regression(self, pred, target):
#         return self.loss_mse(pred, target) + 0.1 * self.loss_smooth_l1(pred, target)

#     def forward(self, *batch_dt):
#         distances1 = batch_dt[0].to(torch.float32).to(self.Device)
#         distances2 = batch_dt[1].to(torch.float32).to(self.Device)

#         distances_pred1, distances_pred2 = self.main_process(*batch_dt)

#         loss1 = self._loss_regression(distances_pred1, distances1)
#         loss2 = self._loss_regression(distances_pred2, distances2)

#         return self.Lambda1 * loss1 + self.Lambda2 * loss2

#     def test(self, *batch_dt):
#         distances_pred1, distances_pred2 = self.main_process(*batch_dt)

#         return distances_pred1, distances_pred2