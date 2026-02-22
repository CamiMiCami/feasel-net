import tensorflow as tf

# NEW
def augmentation (image, label, apply_flip):
    """
    Applies data augmentation to the input image based on the apply_flip flag.
    Can be modified based on the user's preference.
    
    Parameters:
    image (tf.Tensor): The input image tensor.
    label (tf.Tensor): The corresponding label of the image.
    apply_flip (bool): A boolean flag indicating whether to apply random flips.

    Returns:
    tf.Tensor, tf.Tensor: The augmented image and its corresponding label.
    """
    if apply_flip == True:
        image = tf.image.stateless_random_flip_left_right(image=image, seed=[42,0])
        image = tf.image.stateless_random_flip_up_down(image=image, seed=[42,0])
    return image, label