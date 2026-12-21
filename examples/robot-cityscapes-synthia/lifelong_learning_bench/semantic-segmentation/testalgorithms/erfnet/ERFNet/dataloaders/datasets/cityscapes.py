import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np
from PIL import Image
from torch.utils import data
from mypath import Path
from torchvision import transforms
from dataloaders import custom_transforms as tr

class CityscapesSegmentation(data.Dataset):
    NUM_CLASSES = 30 # 25

    def __init__(self, args, root=Path.db_root_dir('cityscapes'), data=None, split="train"):

        self.root = root
        self.split = split
        self.args = args
        self.images = {}
        self.disparities = {}
        self.labels = {}

        self.disparities_base = os.path.join(self.root, self.split, "depth", "cityscapes_real")

        if data is None:
            raise ValueError(
                f"CityscapesSegmentation requires a 'data' argument for split='{split}', but received None. "
                "Ensure the dataset is correctly passed from the Ianvs/Sedna pipeline."
            )

        # Handle BaseDataSource (has .x and .y attributes)
        if hasattr(data, "x"):
            raw_x = data.x
            if len(raw_x) == 0:
                raise ValueError(f"data.x is empty for split='{split}'.")

            self.images[split] = [img[0] for img in raw_x]

            if len(raw_x[0]) == 1:
                # Only RGB, no depth — reuse RGB as depth placeholder
                self.disparities[split] = self.images[split]
            elif len(raw_x[0]) >= 2:
                self.disparities[split] = [img[1] for img in raw_x]
            else:
                self.disparities[split] = self.images[split]

            # data.y may be None during inference; handle gracefully
            if hasattr(data, "y") and data.y is not None:
                self.labels[split] = [
                    y[0] if not isinstance(y, str) and hasattr(y, "__getitem__") else y
                    for y in data.y
                ]
            else:
                self.labels[split] = None

        # Handle plain list/tuple/array of paths
        else:
            raw = list(data)
            if not raw:
                raise ValueError(f"data is empty for split='{split}'.")

            if isinstance(raw[0], (list, tuple, np.ndarray)):
                self.images[split] = [img[0] for img in raw]
                if len(raw[0]) >= 2:
                    self.disparities[split] = [img[1] for img in raw]
                else:
                    self.disparities[split] = [img[0] for img in raw]
                self.labels[split] = [img[0] for img in raw]
            else:
                self.images[split] = raw
                self.disparities[split] = raw
                # A plain list is also how evaluation passes label paths
                # (accuracy.py: make_data_loader(args, test_data=y_true)).
                self.labels[split] = raw

        self.ignore_index = 255

        if len(self.images[split]) == 0:
            raise Exception("No RGB images for split=[%s] found in %s" % (split, self.root))
        if len(self.disparities[split]) == 0:
            raise Exception("No depth images for split=[%s] found in %s" % (split, self.disparities_base))

        print("Found %d %s RGB images" % (len(self.images[split]), split))
        print("Found %d %s disparity images" % (len(self.disparities[split]), split))


    def __len__(self):
        return len(self.images[self.split])

    def __getitem__(self, index):
        img_path = self.images[self.split][index].rstrip()
        disp_path = self.disparities[self.split][index].rstrip()
        try:
            labels = self.labels[self.split]
            if labels is not None:
                lbl_path = labels[index].rstrip()
                _img = Image.open(img_path).convert('RGB')
                _depth = Image.open(disp_path)
                _target = Image.open(lbl_path)
                sample = {'image': _img, 'depth': _depth, 'label': _target}
            else:
                _img = Image.open(img_path).convert('RGB')
                _depth = Image.open(disp_path)
                sample = {'image': _img, 'depth': _depth, 'label': _img}
        except Exception:
            _img = Image.open(img_path).convert('RGB')
            _depth = Image.open(disp_path)
            sample = {'image': _img, 'depth': _depth, 'label': _img}

        if self.split == 'train':
            return self.transform_tr(sample)
        elif self.split == 'val':
            return self.transform_val(sample), img_path
        elif self.split == 'test':
            return self.transform_ts(sample), img_path
        elif self.split == 'custom_resize':
            return self.transform_ts(sample), img_path


    def recursive_glob(self, rootdir='.', suffix=''):
        """Performs recursive glob with given suffix and rootdir
            :param rootdir is the root directory
            :param suffix is the suffix to be searched
        """
        return [os.path.join(looproot, filename)
                for looproot, _, filenames in os.walk(rootdir)
                for filename in filenames if filename.endswith(suffix)]

    def transform_tr(self, sample):
        composed_transforms = transforms.Compose([
            tr.CropBlackArea(),
            tr.RandomHorizontalFlip(),
            tr.RandomScaleCrop(base_size=self.args.base_size, crop_size=self.args.crop_size, fill=255),
            tr.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            tr.ToTensor()])

        return composed_transforms(sample)

    def transform_val(self, sample):

        composed_transforms = transforms.Compose([
            tr.CropBlackArea(),
            tr.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            tr.ToTensor()])

        return composed_transforms(sample)

    def transform_ts(self, sample):
        eval_size = getattr(self.args, "eval_size", None)
        if eval_size is not None:
            if sample['image'].size != eval_size:
                sample['image'] = sample['image'].resize(eval_size, Image.BILINEAR)
            if sample['depth'].size != eval_size:
                sample['depth'] = sample['depth'].resize(eval_size, Image.BILINEAR)
            if sample['label'].size != eval_size:
                sample['label'] = sample['label'].resize(eval_size, Image.NEAREST)

        composed_transforms = transforms.Compose([
            tr.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            tr.ToTensor()])

        return composed_transforms(sample)

if __name__ == '__main__':
    from dataloaders.utils import decode_segmap
    from torch.utils.data import DataLoader
    import matplotlib.pyplot as plt
    import argparse

    parser = argparse.ArgumentParser()
    args = parser.parse_args()
    args.base_size = 513
    args.crop_size = 513

    cityscapes_train = CityscapesSegmentation(args, split='train')

    dataloader = DataLoader(cityscapes_train, batch_size=2, shuffle=True, num_workers=2)

    for ii, sample in enumerate(dataloader):
        for jj in range(sample["image"].size()[0]):
            img = sample['image'].numpy()
            gt = sample['label'].numpy()
            tmp = np.array(gt[jj]).astype(np.uint8)
            segmap = decode_segmap(tmp, dataset='cityscapes')
            img_tmp = np.transpose(img[jj], axes=[1, 2, 0])
            img_tmp *= (0.229, 0.224, 0.225)
            img_tmp += (0.485, 0.456, 0.406)
            img_tmp *= 255.0
            img_tmp = img_tmp.astype(np.uint8)
            plt.figure()
            plt.title('display')
            plt.subplot(211)
            plt.imshow(img_tmp)
            plt.subplot(212)
            plt.imshow(segmap)

        if ii == 1:
            break

    plt.show(block=True)
