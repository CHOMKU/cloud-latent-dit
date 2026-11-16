import argparse
from earthcloud.inference import infer_source

if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Export Earth/cloud latents from an INSAT-3DR India scene.')
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--source', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    r = infer_source(args.checkpoint, args.source, args.output)
    print({'output': args.output, 'image_shape': list(r['input_K'].shape), 'latent_shape': list(r['earth_latent'].shape)})
