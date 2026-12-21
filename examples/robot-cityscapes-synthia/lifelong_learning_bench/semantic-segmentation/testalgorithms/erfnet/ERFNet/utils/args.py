import torch as _torch


class TrainArgs:
    def __init__(self, **kwargs):
        self.depth = False
        self.dataset = 'cityscapes'
        self.workers = 0
        self.base_size = 1024
        self.crop_size = 768
        self.loss_type = 'ce'
        self.epochs = kwargs.get("epochs", 1)
        self.start_epoch = 0

        self.num_class = [13, 30, 30]
        self.current_domain = 0
        self.next_domain = 1

        self.state = None
        self.batch_size = 2
        self.val_batch_size = 1
        self.use_balanced_weights = False

        self.lr = kwargs.get("learning_rate", 1e-4)
        self.lr_scheduler = 'cos'
        self.momentum = 0.9
        self.weight_decay = 2.5e-5
        self.no_cuda = not _torch.cuda.is_available()
        self.gpu_ids = 0

        self.seed = 1
        self.resume = None
        self.checkname = 'erfnet_RA_parallel'
        self.ft = True
        self.eval_interval = kwargs.get("eval_interval", 50)
        self.no_val = kwargs.get("no_val", True)
        self.cuda = _torch.cuda.is_available()
        self.savedir = './dataset/mdil-ss/save'


class ValArgs:
    def __init__(self, **kwargs):
        self.dataset = 'cityscapes'
        self.workers = 0
        self.base_size = 1024
        self.crop_size = 768
        # Common (width, height) for evaluation so mixed-resolution domains
        # (Cityscapes 2048x1024, Synthia/Cloud-Robotics 1280x760) produce
        # uniform prediction shapes for Sedna's DefaultInferenceIntegrate.
        # Both dimensions must be divisible by 8 (ERFNet stride factor).
        self.eval_size = (1280, 760)
        self.batch_size = 6
        self.val_batch_size = 1
        self.test_batch_size = 1

        self.num_class = [13, 30, 30]
        self.current_domain = 0
        self.next_domain = 1

        self.no_cuda = not _torch.cuda.is_available()
        self.gpu_ids = 0
        self.checkname = None
        self.weight_path = "./models/530_exp3_2.pth"
        self.save_predicted_image = False
        self.color_label_save_path = './test/color'
        self.merge_label_save_path = './test/merge'
        self.label_save_path = './test/label'
        self.merge = True
        self.depth = False
        self.cuda = _torch.cuda.is_available()
