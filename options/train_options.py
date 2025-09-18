from .base_options import BaseOptions


class TrainOptions(BaseOptions):
    def initialize(self):
        self.isTrain = True
        BaseOptions.initialize(self)

        self.parser.add_argument('--c_lr', type=float, default=0.0002, help='initial learning rate for adam')
        self.parser.add_argument('--beta1', type=float, default=0.5, help='momentum term of adam')
        self.parser.add_argument('--lr_policy', type=str, default='step', help='learning rate policy: lambda|step|plateau')
        self.parser.add_argument('--lr_decay_iters', type=int, default=50, help='multiply by a gamma every lr_decay_iters iterations')
        self.parser.add_argument('--print_freq', type=int, default=10, help='frequency of showing training results on console')
        self.parser.add_argument('--pre_epoch', type=int, default=50, help='number of epochs to train before starting the main training loop')
        self.parser.add_argument('--if_load_model', type=lambda x: (str(x).lower() == "true"), default=True, help='if load model, default load last model')
        
        # gradually train
        self.parser.add_argument('--discard_ratio', type=float, default=0.1, help='the ratio of samples to discard of low confidence')
        self.parser.add_argument('--g_epoch', type=int, default=10, help='number of epochs to train the GAN model in a single z')
        self.parser.add_argument('--g_steps', type=int, default=3, help='number of steps in GAN')
        self.parser.add_argument('--g_C_lr', type=float, default=0.00002, help='initial learning rate for adam in GAN model')
        self.parser.add_argument('--g_beta1', type=float, default=0.5, help='momentum term of adam in GAN model')
        self.parser.add_argument('--g_beta2', type=float, default=0.999, help='momentum term of adam in GAN model')
        self.parser.add_argument('--lambda_pseudo', type=float, default=1, help='lambda of pseudo-label loss when training classifier')
        self.parser.add_argument('--if_train_encoder', type=lambda x: (str(x).lower() == "true"), default=True, help='if train encoder')
        self.parser.add_argument('--if_save_model', type=lambda x: (str(x).lower() == "true"), default=False, help='if save model')
        
        self.parser.add_argument('--if_log', type=lambda x: (str(x).lower() == "true"), default=False, help='if log')
