
from medmnist import ChestMNIST

names = ['atelectasis','cardiomegaly','effusion','infiltration','mass','nodule','pneumonia','pneumothorax','consolidation','edema','emphysema','fibrosis','pleural_thickening','hernia']

for split in ['train','val']:
    y = ChestMNIST(split=split, size=64, root='/SLURM/home/slurm_s202359170/.medmnist', download=False).labels
    for a,b in [('effusion','pneumothorax'),('pneumothorax','emphysema'),('cardiomegaly','effusion'),('effusion','edema')]:
        i,j = names.index(a), names.index(b)
        both = int((y[:,i]*y[:,j]).sum())
        lift = (y[:,i]*y[:,j]).mean() / (y[:,i].mean()*y[:,j].mean())
        print(split, a, b, both, round(lift,2))
