"""Image loading and preprocessing utilities for 3D TIFF stacks."""

import numpy as np
from pathlib import Path
from typing import Union, Tuple, Optional, Dict, Any
import tifffile
from scipy import ndimage
from skimage import filters
try:
    import h5py
    HAS_H5PY = True
except ImportError:
    HAS_H5PY = False


def _read_dataset_chunked(dset, slab_target_bytes: int = 256 * 1024 * 1024) -> np.ndarray:
    """
    Read an HDF5 dataset into memory in chunk-aligned slabs along axis 0.

    Reading whole chunks (rather than ``dset[:]``, which lets h5py buffer the
    entire dataset at once) keeps the transient decode buffer bounded and avoids
    partial-chunk read-modify overhead on compressed data. The full array is
    still returned - this is an eager load.

    Parameters
    ----------
    dset : h5py.Dataset
        Open dataset to read.
    slab_target_bytes : int
        Approximate size of each read slab. The slab height is rounded up to a
        multiple of the dataset's chunk size along axis 0.

    Returns
    -------
    np.ndarray
        Full dataset contents with the same shape and dtype.
    """
    shape = dset.shape
    dtype = dset.dtype
    out = np.empty(shape, dtype=dtype)

    n0 = shape[0]
    chunk0 = dset.chunks[0] if dset.chunks is not None else n0

    plane_bytes = int(np.prod(shape[1:], dtype=np.int64)) * dtype.itemsize
    row_bytes = max(plane_bytes * chunk0, 1)
    n_rows = max(1, int(slab_target_bytes // row_bytes))
    step = min(n0, chunk0 * n_rows)

    for z0 in range(0, n0, step):
        z1 = min(z0 + step, n0)
        out[z0:z1] = dset[z0:z1]

    return out


def _discover_3d_dataset(f) -> Optional[str]:
    """
    Find the path to the largest dataset that is 3D after squeezing singletons.

    Parameters
    ----------
    f : h5py.File
        Open HDF5 file.

    Returns
    -------
    str or None
        HDF5 path of the chosen dataset, or None if no 3D dataset exists.
    """
    candidates = []

    def _visit(name, obj):
        if isinstance(obj, h5py.Dataset):
            non_singleton = [s for s in obj.shape if s > 1]
            if len(non_singleton) == 3:
                candidates.append((int(np.prod(obj.shape, dtype=np.int64)), name))

    f.visititems(_visit)

    if not candidates:
        return None

    candidates.sort(reverse=True)
    if len(candidates) > 1:
        print(f"  Multiple 3D datasets found; using largest: '{candidates[0][1]}'")
        print(f"    Others: {[c[1] for c in candidates[1:5]]}")

    return candidates[0][1]


def get_imaris_metadata(file_path: Union[str, Path]) -> Dict[str, Any]:
    """
    Get metadata from an Imaris .ims file without loading the full image.

    Parameters
    ----------
    file_path : str or Path
        Path to Imaris .ims file

    Returns
    -------
    metadata : dict
        Metadata including shape, voxel spacing, channel count and channel
        names
    """
    if not HAS_H5PY:
        return {}

    file_path = Path(file_path)
    if not file_path.exists() or not file_path.suffix.lower() == '.ims':
        return {}

    def _get_attr_value(attrs, name):
        val = attrs.get(name, None)
        if val is None:
            return None
        if hasattr(val, '__iter__') and not isinstance(val, (str, bytes)):
            try:
                val = b''.join(val).decode('utf-8')
            except:
                val = ''.join(v.decode('utf-8') if isinstance(v, bytes) else str(v) for v in val)
        elif isinstance(val, bytes):
            val = val.decode('utf-8')
        return val

    metadata = {}
    try:
        with h5py.File(file_path, 'r') as f:
            # Count channels
            if 'DataSet/ResolutionLevel 0/TimePoint 0' in f:
                channels = [k for k in f['DataSet/ResolutionLevel 0/TimePoint 0'].keys()
                           if k.startswith('Channel')]
                metadata['n_channels'] = len(channels)
                # names as Imaris shows them ('' where none is stored)
                metadata['channel_names'] = [
                    (_get_attr_value(f[f'DataSetInfo/Channel {c}'].attrs, 'Name') or '')
                    if f'DataSetInfo/Channel {c}' in f else ''
                    for c in range(len(channels))]

            # Get dimensions and spacing
            if 'DataSetInfo' in f and 'Image' in f['DataSetInfo']:
                img_info = f['DataSetInfo']['Image']

                x_val = _get_attr_value(img_info.attrs, 'X')
                y_val = _get_attr_value(img_info.attrs, 'Y')
                z_val = _get_attr_value(img_info.attrs, 'Z')

                if x_val:
                    metadata['x_size'] = int(float(x_val))
                if y_val:
                    metadata['y_size'] = int(float(y_val))
                if z_val:
                    metadata['z_size'] = int(float(z_val))

                # Get voxel spacing from extents
                try:
                    ext_min_x = float(_get_attr_value(img_info.attrs, 'ExtMin0') or 0)
                    ext_max_x = float(_get_attr_value(img_info.attrs, 'ExtMax0') or 0)
                    ext_min_y = float(_get_attr_value(img_info.attrs, 'ExtMin1') or 0)
                    ext_max_y = float(_get_attr_value(img_info.attrs, 'ExtMax1') or 0)
                    ext_min_z = float(_get_attr_value(img_info.attrs, 'ExtMin2') or 0)
                    ext_max_z = float(_get_attr_value(img_info.attrs, 'ExtMax2') or 0)

                    if metadata.get('x_size', 0) > 0:
                        metadata['x_spacing'] = (ext_max_x - ext_min_x) / metadata['x_size']
                    if metadata.get('y_size', 0) > 0:
                        metadata['y_spacing'] = (ext_max_y - ext_min_y) / metadata['y_size']
                    if metadata.get('z_size', 0) > 0:
                        metadata['z_spacing'] = (ext_max_z - ext_min_z) / metadata['z_size']
                except:
                    pass
    except:
        pass

    return metadata


def load_tiff_stack(file_path: Union[str, Path]) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Load a 3D TIFF stack.

    Parameters
    ----------
    file_path : str or Path
        Path to TIFF file

    Returns
    -------
    image : np.ndarray
        3D image array (Z, Y, X)
    metadata : dict
        Image metadata including shape, dtype, spacing
    """
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"Image file not found: {file_path}")

    try:
        with tifffile.TiffFile(file_path) as tif:
            image = tif.asarray()

            metadata = {
                'shape': image.shape,
                'dtype': image.dtype,
                'axes': getattr(tif.series[0], 'axes', None),
                'resolution': getattr(tif.series[0], 'resolution', None)
            }

            # Extract pixel spacing from ImageJ metadata if available
            if hasattr(tif, 'imagej_metadata') and tif.imagej_metadata:
                ij_meta = tif.imagej_metadata
                if 'spacing' in ij_meta:
                    metadata['z_spacing'] = ij_meta['spacing']
                if 'unit' in ij_meta:
                    metadata['unit'] = ij_meta['unit']

    except Exception as e:
        raise ValueError(f"Failed to load TIFF file {file_path}: {str(e)}")

    if len(image.shape) < 3:
        raise ValueError(f"Image is not a valid 3D stack. Shape: {image.shape}")

    print(f"Loaded image: {image.shape}, dtype: {image.dtype}")

    return image, metadata


def load_imaris_stack(file_path: Union[str, Path],
                     channel: int = 0,
                     resolution_level: int = 0,
                     verbose: bool = True) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Load a 3D image from an Imaris .ims file.

    Parameters
    ----------
    file_path : str or Path
        Path to Imaris .ims file
    channel : int
        Channel index to load (default: 0)
    resolution_level : int
        Resolution level to load (0 = full resolution, higher = downsampled)
    verbose : bool
        Print the shapes read and the anisotropy (default: True)

    Returns
    -------
    image : np.ndarray
        3D image array (Z, Y, X)
    metadata : dict
        Image metadata including shape, dtype, spacing, and channel info
    """
    if not HAS_H5PY:
        raise ImportError(
            "h5py is required to load Imaris files. "
            "Install it with: pip install h5py"
        )

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"Imaris file not found: {file_path}")

    if not file_path.suffix.lower() == '.ims':
        raise ValueError(f"File must have .ims extension: {file_path}")

    say = print if verbose else (lambda *args, **kwargs: None)

    def _get_attr_value(attrs, name):
        """Extract attribute value, handling byte arrays."""
        val = attrs.get(name, None)
        if val is None:
            return None
        if hasattr(val, '__iter__') and not isinstance(val, (str, bytes)):
            try:
                val = b''.join(val).decode('utf-8')
            except:
                val = ''.join(v.decode('utf-8') if isinstance(v, bytes) else str(v) for v in val)
        elif isinstance(val, bytes):
            val = val.decode('utf-8')
        return val

    try:
        with h5py.File(file_path, 'r') as f:
            dataset_path = f'/DataSet/ResolutionLevel {resolution_level}/TimePoint 0/Channel {channel}/Data'

            if dataset_path not in f:
                available_channels = [
                    key for key in f[f'/DataSet/ResolutionLevel {resolution_level}/TimePoint 0'].keys()
                    if key.startswith('Channel')
                ]
                raise ValueError(
                    f"Channel {channel} not found. Available channels: {available_channels}"
                )

            dataset = f[dataset_path]
            image = _read_dataset_chunked(dataset)

            raw_shape = image.shape
            say(f"  Raw HDF5 shape: {raw_shape}")

            # Imaris stores data in different formats depending on export settings
            if image.ndim == 5:
                image = image[:, :, :, 0, 0]
                say(f"  After channel extraction: {image.shape}")

            metadata = {
                'dtype': image.dtype,
                'channel': channel,
                'resolution_level': resolution_level,
                'raw_shape': raw_shape,
            }

            # Read actual image dimensions from metadata (HDF5 may be padded)
            actual_x, actual_y, actual_z = None, None, None
            if 'DataSetInfo' in f and 'Image' in f['DataSetInfo']:
                img_info = f['DataSetInfo']['Image']

                # Get actual dimensions
                x_val = _get_attr_value(img_info.attrs, 'X')
                y_val = _get_attr_value(img_info.attrs, 'Y')
                z_val = _get_attr_value(img_info.attrs, 'Z')

                if x_val is not None:
                    actual_x = int(float(x_val))
                if y_val is not None:
                    actual_y = int(float(y_val))
                if z_val is not None:
                    actual_z = int(float(z_val))

                if actual_z and actual_y and actual_x:
                    say(f"  Metadata dimensions: Z={actual_z}, Y={actual_y}, X={actual_x}")

                    # Crop to actual dimensions if HDF5 is larger (padded)
                    if (image.shape[0] > actual_z or
                        image.shape[1] > actual_y or
                        image.shape[2] > actual_x):
                        image = image[:actual_z, :actual_y, :actual_x]
                        say(f"  Cropped to actual size: {image.shape}")

                    metadata['actual_dimensions'] = (actual_z, actual_y, actual_x)

            metadata['shape'] = image.shape
            say(f"  Final shape: (z={image.shape[0]}, y={image.shape[1]}, x={image.shape[2]})")

            # Calculate voxel spacing from extents
            if 'DataSetInfo' in f and 'Image' in f['DataSetInfo']:
                img_info = f['DataSetInfo']['Image']

                try:
                    ext_min_x = float(_get_attr_value(img_info.attrs, 'ExtMin0') or 0)
                    ext_max_x = float(_get_attr_value(img_info.attrs, 'ExtMax0') or 0)
                    ext_min_y = float(_get_attr_value(img_info.attrs, 'ExtMin1') or 0)
                    ext_max_y = float(_get_attr_value(img_info.attrs, 'ExtMax1') or 0)
                    ext_min_z = float(_get_attr_value(img_info.attrs, 'ExtMin2') or 0)
                    ext_max_z = float(_get_attr_value(img_info.attrs, 'ExtMax2') or 0)

                    z_size, y_size, x_size = image.shape
                    if x_size > 0 and (ext_max_x - ext_min_x) > 0:
                        metadata['x_spacing'] = (ext_max_x - ext_min_x) / x_size
                    if y_size > 0 and (ext_max_y - ext_min_y) > 0:
                        metadata['y_spacing'] = (ext_max_y - ext_min_y) / y_size
                    if z_size > 0 and (ext_max_z - ext_min_z) > 0:
                        metadata['z_spacing'] = (ext_max_z - ext_min_z) / z_size

                    if 'x_spacing' in metadata and 'z_spacing' in metadata:
                        metadata['anisotropy'] = metadata['z_spacing'] / metadata['x_spacing']
                except:
                    pass

    except Exception as e:
        raise ValueError(f"Failed to load Imaris file {file_path}: {str(e)}")

    if len(image.shape) < 3:
        raise ValueError(f"Image is not a valid 3D stack. Shape: {image.shape}")

    # NOTE: Y-flip removed - was causing Cellpose to fail
    # If labels appear flipped relative to raw data, the flip should be applied
    # AFTER segmentation when saving/loading labels, not to the raw image

    say(f"Loaded image: {image.shape}, dtype: {image.dtype}")
    if 'anisotropy' in metadata:
        say(f"  Z-anisotropy: {metadata['anisotropy']:.2f}")

    return image, metadata


def load_h5_stack(file_path: Union[str, Path],
                  dataset: Optional[str] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Load a 3D volume from a generic HDF5 (.h5/.hdf5) file.

    The file is expected to hold a single 3D (Z, Y, X) dataset. If ``dataset``
    is not given, the largest 3D dataset in the file is auto-discovered. Data is
    read in chunk-aligned slabs to respect the file's native chunking.

    Parameters
    ----------
    file_path : str or Path
        Path to the HDF5 file.
    dataset : str, optional
        Explicit HDF5 path to the volume (e.g. 'exported_data'). If None, the
        largest 3D dataset is used.

    Returns
    -------
    image : np.ndarray
        3D image array (Z, Y, X).
    metadata : dict
        Metadata including dataset path, shape, dtype, chunk shape, compression,
        and voxel spacing/anisotropy when discoverable.
    """
    if not HAS_H5PY:
        raise ImportError(
            "h5py is required to load HDF5 files. Install it with: pip install h5py"
        )

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"HDF5 file not found: {file_path}")

    try:
        with h5py.File(file_path, 'r') as f:
            dataset_path = dataset if dataset is not None else _discover_3d_dataset(f)

            if dataset_path is None:
                raise ValueError(
                    "No 3D dataset found in file. Pass an explicit 'dataset' path."
                )
            if dataset_path not in f:
                raise ValueError(f"Dataset '{dataset_path}' not found in {file_path}")

            dset = f[dataset_path]
            chunks = dset.chunks
            compression = dset.compression

            print(f"  Dataset: '{dataset_path}'")
            print(f"  HDF5 shape: {dset.shape}, dtype: {dset.dtype}")
            print(f"  Chunks: {chunks}, compression: {compression}")

            if dset.ndim == 3:
                image = _read_dataset_chunked(dset)
            else:
                # Rare: extra singleton axes (e.g. (1, Z, Y, X)). Squeeze to 3D.
                image = np.squeeze(dset[:])
                if image.ndim != 3:
                    raise ValueError(
                        f"Expected a 3D volume after squeezing, got shape {image.shape}"
                    )

            metadata = {
                'dataset': dataset_path,
                'shape': image.shape,
                'dtype': image.dtype,
                'chunks': chunks,
                'compression': compression,
            }

            # Voxel spacing: HDF5 'element_size_um' convention is (z, y, x).
            elem = dset.attrs.get('element_size_um', None)
            if elem is not None:
                try:
                    elem = np.asarray(elem, dtype=float).ravel()
                    if elem.size == 3:
                        metadata['z_spacing'] = float(elem[0])
                        metadata['y_spacing'] = float(elem[1])
                        metadata['x_spacing'] = float(elem[2])
                        if metadata['x_spacing'] > 0:
                            metadata['anisotropy'] = (
                                metadata['z_spacing'] / metadata['x_spacing']
                            )
                except (TypeError, ValueError):
                    pass

    except Exception as e:
        raise ValueError(f"Failed to load HDF5 file {file_path}: {str(e)}")

    if image.ndim < 3:
        raise ValueError(f"Image is not a valid 3D stack. Shape: {image.shape}")

    print(f"Loaded image: {image.shape}, dtype: {image.dtype}")
    if 'anisotropy' in metadata:
        print(f"  Z-anisotropy: {metadata['anisotropy']:.2f}")

    return image, metadata


def load_volume(file_path: Union[str, Path],
                channel: int = 0,
                dataset: Optional[str] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Load a 3D volume, dispatching on file extension.

    Supports Imaris (.ims), TIFF (.tif/.tiff), and generic HDF5 (.h5/.hdf5).

    Parameters
    ----------
    file_path : str or Path
        Path to the image file.
    channel : int
        Channel index (Imaris only; ignored for TIFF/HDF5).
    dataset : str, optional
        Explicit HDF5 dataset path (HDF5 only).

    Returns
    -------
    image : np.ndarray
        3D image array (Z, Y, X).
    metadata : dict
        Format-specific metadata.
    """
    file_path = Path(file_path)
    suffix = file_path.suffix.lower()

    if suffix == '.ims':
        return load_imaris_stack(file_path, channel=channel)
    if suffix in ('.h5', '.hdf5', '.hdf'):
        return load_h5_stack(file_path, dataset=dataset)
    if suffix in ('.tif', '.tiff'):
        return load_tiff_stack(file_path)

    raise ValueError(
        f"Unsupported file type '{suffix}'. Expected .ims, .tif/.tiff, or .h5/.hdf5."
    )


def load_imaris_4d(file_path: Union[str, Path],
                   channel: int = 0,
                   resolution_level: int = 0) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Load a 4D movie (T, Z, Y, X) from an Imaris .ims file.

    Parameters
    ----------
    file_path : str or Path
        Path to Imaris .ims file
    channel : int
        Channel index to load (default: 0)
    resolution_level : int
        Resolution level to load (0 = full resolution)

    Returns
    -------
    volume : np.ndarray
        4D array in (T, Z, Y, X) order
    metadata : dict
        File metadata including dimensions and spacing
    """
    if not HAS_H5PY:
        raise ImportError("h5py is required to load Imaris files.")

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"Imaris file not found: {file_path}")

    try:
        with h5py.File(file_path, 'r') as f:
            res_path = f'/DataSet/ResolutionLevel {resolution_level}'

            if res_path not in f:
                raise ValueError(f"Resolution level {resolution_level} not found")

            # Count timepoints
            timepoints = sorted([
                key for key in f[res_path].keys()
                if key.startswith('TimePoint')
            ], key=lambda x: int(x.split()[-1]))

            n_timepoints = len(timepoints)
            print(f"  Found {n_timepoints} timepoints")

            if n_timepoints == 0:
                raise ValueError("No timepoints found in IMS file")

            # Load first timepoint to get dimensions
            first_tp_path = f'{res_path}/{timepoints[0]}/Channel {channel}/Data'
            if first_tp_path not in f:
                available = [k for k in f[f'{res_path}/{timepoints[0]}'].keys()]
                raise ValueError(f"Channel {channel} not found. Available: {available}")

            # Imaris stores blocks zero-padded to its chunk size; the channel
            # group's ImageSize attributes give the logical image inside them
            stored = f[first_tp_path]
            logical = stored.shape
            sizes = f[f'{res_path}/{timepoints[0]}/Channel {channel}'].attrs
            try:
                logical = tuple(
                    int(float(b''.join(np.ravel(sizes[f'ImageSize{a}'])).decode()))
                    for a in 'ZYX')
            except (KeyError, ValueError, TypeError):
                pass
            crop = tuple(slice(0, min(n, s)) for n, s in zip(logical, stored.shape))

            first_frame = stored[crop]
            z_dim, y_dim, x_dim = first_frame.shape
            dtype = first_frame.dtype

            print(f"  Frame dimensions: Z={z_dim}, Y={y_dim}, X={x_dim}")

            # Allocate 4D array
            volume = np.zeros((n_timepoints, z_dim, y_dim, x_dim), dtype=dtype)
            volume[0] = first_frame

            # Load remaining timepoints
            for t_idx, tp_name in enumerate(timepoints[1:], start=1):
                tp_path = f'{res_path}/{tp_name}/Channel {channel}/Data'
                volume[t_idx] = f[tp_path][crop]

                if (t_idx + 1) % 20 == 0:
                    print(f"  Loaded {t_idx + 1}/{n_timepoints} frames...")

            # Collect metadata
            metadata = {
                'shape': volume.shape,
                'dtype': volume.dtype,
                'n_timepoints': n_timepoints,
                'n_slices': z_dim,
                'channel': channel,
                'resolution_level': resolution_level,
            }

            # Try to get spacing/voxel info from DataSetInfo
            if 'DataSetInfo' in f and 'Image' in f['DataSetInfo']:
                info = f['DataSetInfo']['Image']

                # Extract all attributes
                for attr in info.attrs:
                    try:
                        val = info.attrs[attr]
                        if isinstance(val, bytes):
                            val = val.decode('utf-8')
                        metadata[f'imaris_{attr}'] = val
                    except:
                        pass

                # Calculate voxel sizes from extents
                try:
                    def get_attr(name):
                        val = info.attrs.get(name, None)
                        if val is None:
                            return None
                        # Handle byte arrays like [b'5' b'1' b'2'] -> "512"
                        if hasattr(val, '__iter__') and not isinstance(val, (str, bytes)):
                            # It's an array of bytes - join and decode
                            try:
                                val = b''.join(val).decode('utf-8')
                            except:
                                val = ''.join(v.decode('utf-8') if isinstance(v, bytes) else str(v) for v in val)
                        elif isinstance(val, bytes):
                            val = val.decode('utf-8')
                        return float(val)

                    # Get image dimensions in pixels
                    img_x = get_attr('X')
                    img_y = get_attr('Y')
                    img_z = get_attr('Z')

                    # Get physical extents (in microns)
                    ext_min_x = get_attr('ExtMin0')
                    ext_max_x = get_attr('ExtMax0')
                    ext_min_y = get_attr('ExtMin1')
                    ext_max_y = get_attr('ExtMax1')
                    ext_min_z = get_attr('ExtMin2')
                    ext_max_z = get_attr('ExtMax2')

                    # Calculate voxel sizes
                    if all(v is not None for v in [img_x, ext_min_x, ext_max_x]):
                        voxel_x = (ext_max_x - ext_min_x) / img_x
                        metadata['voxel_size_x'] = voxel_x

                    if all(v is not None for v in [img_y, ext_min_y, ext_max_y]):
                        voxel_y = (ext_max_y - ext_min_y) / img_y
                        metadata['voxel_size_y'] = voxel_y

                    if all(v is not None for v in [img_z, ext_min_z, ext_max_z]):
                        voxel_z = (ext_max_z - ext_min_z) / img_z
                        metadata['voxel_size_z'] = voxel_z

                except Exception as e:
                    pass  # Voxel size calculation failed, continue without

            # Try to get time info from TimeInfo
            if 'DataSetInfo' in f and 'TimeInfo' in f['DataSetInfo']:
                time_info = f['DataSetInfo']['TimeInfo']
                try:
                    # Get frame interval if available
                    if 'DatasetTimePoints' in time_info.attrs:
                        n_tp = int(time_info.attrs['DatasetTimePoints'])
                        metadata['dataset_timepoints'] = n_tp

                    # Try to get timestamps for first two frames
                    if 'TimePoint1' in time_info.attrs and 'TimePoint2' in time_info.attrs:
                        t1 = time_info.attrs['TimePoint1']
                        t2 = time_info.attrs['TimePoint2']
                        if isinstance(t1, bytes):
                            t1 = t1.decode('utf-8')
                        if isinstance(t2, bytes):
                            t2 = t2.decode('utf-8')
                        # Parse ISO format timestamps if possible
                        from datetime import datetime
                        try:
                            dt1 = datetime.fromisoformat(t1.replace('Z', '+00:00'))
                            dt2 = datetime.fromisoformat(t2.replace('Z', '+00:00'))
                            frame_interval = (dt2 - dt1).total_seconds()
                            metadata['frame_interval'] = frame_interval
                        except:
                            pass
                except:
                    pass

            print(f"Loaded 4D volume: {volume.shape} (T={n_timepoints}, Z={z_dim}, Y={y_dim}, X={x_dim})")

    except Exception as e:
        raise ValueError(f"Failed to load Imaris 4D file {file_path}: {str(e)}")

    return volume, metadata


def load_dual_channel(nuclei_path: Union[str, Path] = None,
                     cell_path: Union[str, Path] = None,
                     imaris_path: Union[str, Path] = None,
                     nuclei_channel: int = 0,
                     cell_channel: int = 1) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any], Dict[str, Any]]:
    """
    Load dual-channel data from either TIFF or Imaris files.

    Parameters
    ----------
    nuclei_path : str or Path, optional
        Path to nuclei TIFF file (for TIFF mode)
    cell_path : str or Path, optional
        Path to cell TIFF file (for TIFF mode)
    imaris_path : str or Path, optional
        Path to Imaris .ims file (for Imaris mode)
    nuclei_channel : int
        Channel index for nuclei in Imaris file (default: 0)
    cell_channel : int
        Channel index for cells in Imaris file (default: 1)

    Returns
    -------
    nuclei_img : np.ndarray
        Nuclei channel 3D array
    cell_img : np.ndarray
        Cell channel 3D array
    nuclei_meta : dict
        Nuclei metadata
    cell_meta : dict
        Cell metadata
    """
    if imaris_path is not None:
        print(f"Loading from Imaris file: {imaris_path}")
        print(f"  Nuclei channel: {nuclei_channel}")
        print(f"  Cell channel: {cell_channel}")

        print("\nLoading nuclei channel...")
        nuclei_img, nuclei_meta = load_imaris_stack(imaris_path, channel=nuclei_channel)
        print(f"  Shape: {nuclei_img.shape}, dtype: {nuclei_img.dtype}")

        print("\nLoading cell channel...")
        cell_img, cell_meta = load_imaris_stack(imaris_path, channel=cell_channel)
        print(f"  Shape: {cell_img.shape}, dtype: {cell_img.dtype}")

    elif nuclei_path is not None and cell_path is not None:
        print("Loading nuclei channel...")
        nuclei_img, nuclei_meta = load_tiff_stack(nuclei_path)
        print(f"  Shape: {nuclei_img.shape}, dtype: {nuclei_img.dtype}")

        print("\nLoading cell channel...")
        cell_img, cell_meta = load_tiff_stack(cell_path)
        print(f"  Shape: {cell_img.shape}, dtype: {cell_img.dtype}")

    else:
        raise ValueError(
            "Must provide either (nuclei_path and cell_path) or imaris_path"
        )

    if nuclei_img.shape != cell_img.shape:
        raise ValueError(
            f"Image shapes must match. Nuclei: {nuclei_img.shape}, Cell: {cell_img.shape}"
        )

    print("\nBoth channels loaded successfully")

    return nuclei_img, cell_img, nuclei_meta, cell_meta


def normalize_image(image: np.ndarray,
                   method: str = 'percentile',
                   percentiles: Tuple[float, float] = (1, 99)) -> np.ndarray:
    """
    Normalize image intensity values.

    Parameters
    ----------
    image : np.ndarray
        Input 3D image array
    method : str
        Normalization method ('percentile', 'minmax', 'zscore')
    percentiles : tuple
        Percentile values for clipping (for 'percentile' method)

    Returns
    -------
    normalized : np.ndarray
        Normalized image array (float32, range 0-1 for percentile/minmax)
    """
    image_norm = image.astype(np.float32)

    if method == 'percentile':
        p_low, p_high = np.percentile(image_norm, percentiles)

        # Handle sparse data where percentiles are identical
        if p_high - p_low < 1e-6:
            print(f"  WARNING: Percentile range too small ({p_low:.4f} - {p_high:.4f})")
            print(f"  Falling back to min-max normalization")
            img_min, img_max = image_norm.min(), image_norm.max()
            if img_max - img_min > 1e-6:
                image_norm = (image_norm - img_min) / (img_max - img_min)
            else:
                print(f"  WARNING: Image has no dynamic range (all values ~{img_min:.4f})")
                image_norm = image_norm * 0.0
        else:
            image_norm = np.clip(image_norm, p_low, p_high)
            image_norm = (image_norm - p_low) / (p_high - p_low)

    elif method == 'minmax':
        img_min, img_max = image_norm.min(), image_norm.max()
        if img_max - img_min > 1e-6:
            image_norm = (image_norm - img_min) / (img_max - img_min)
        else:
            print(f"  WARNING: Image has no dynamic range (all values ~{img_min:.4f})")
            image_norm = image_norm * 0.0

    elif method == 'zscore':
        img_std = image_norm.std()
        if img_std > 1e-6:
            image_norm = (image_norm - image_norm.mean()) / img_std
        else:
            print(f"  WARNING: Image has no variation (std ~0)")
            image_norm = image_norm * 0.0
    else:
        raise ValueError(f"Unknown normalization method: {method}")

    return image_norm


def apply_gaussian_filter(image: np.ndarray,
                         sigma: Union[float, Tuple[float, float, float]] = 1.0) -> np.ndarray:
    """
    Apply 3D Gaussian filter for noise reduction.

    Parameters
    ----------
    image : np.ndarray
        Input 3D image array
    sigma : float or tuple
        Standard deviation for Gaussian kernel. Can be scalar or (z, y, x) tuple

    Returns
    -------
    filtered : np.ndarray
        Filtered image array
    """
    return ndimage.gaussian_filter(image, sigma=sigma)


def resample_to_isotropic(image: np.ndarray,
                         current_spacing: Tuple[float, float, float],
                         target_spacing: Optional[float] = None) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    """
    Resample 3D image to isotropic voxels.

    Parameters
    ----------
    image : np.ndarray
        Input 3D image array (Z, Y, X)
    current_spacing : tuple
        Current pixel spacing (z, y, x) in same units
    target_spacing : float, optional
        Target isotropic spacing. If None, uses minimum of current spacing

    Returns
    -------
    resampled : np.ndarray
        Resampled image array
    new_spacing : tuple
        New isotropic spacing (z, y, x)
    """
    if target_spacing is None:
        target_spacing = min(current_spacing)

    # Calculate zoom factors
    zoom_factors = [cs / target_spacing for cs in current_spacing]

    # Resample the image
    resampled = ndimage.zoom(image, zoom_factors, order=1, prefilter=False)

    new_spacing = (target_spacing, target_spacing, target_spacing)

    print(f"Resampled from {image.shape} to {resampled.shape}")
    print(f"Spacing: {current_spacing} -> {new_spacing}")

    return resampled, new_spacing


def downsample_for_memory(image: np.ndarray,
                         max_memory_gb: float = 8.0,
                         dtype: np.dtype = np.float32) -> Tuple[np.ndarray, float]:
    """
    Downsample image if it would exceed memory limit.

    Parameters
    ----------
    image : np.ndarray
        Input 3D image array
    max_memory_gb : float
        Maximum memory usage in GB
    dtype : np.dtype
        Target data type

    Returns
    -------
    downsampled : np.ndarray
        Downsampled image (if needed)
    downsample_factor : float
        Downsample factor applied (1.0 if no downsampling)
    """
    from skimage import transform

    # Calculate memory usage in GB
    bytes_per_element = np.dtype(dtype).itemsize
    memory_gb = np.prod(image.shape) * bytes_per_element / (1024**3)

    if memory_gb <= max_memory_gb:
        return image.astype(dtype), 1.0

    # Calculate downsample factor needed
    downsample_factor = (memory_gb / max_memory_gb) ** (1/3)

    new_shape = tuple(int(s / downsample_factor) for s in image.shape)
    downsampled = transform.resize(
        image,
        new_shape,
        preserve_range=True,
        anti_aliasing=True,
        order=1
    )

    print(f"Downsampled from {image.shape} to {downsampled.shape}")
    print(f"Memory: {memory_gb:.2f} GB -> {max_memory_gb:.2f} GB")

    return downsampled.astype(dtype), downsample_factor


def validate_channel_quality(image: np.ndarray,
                            channel_name: str = "Channel",
                            min_nonzero_pct: float = 1.0) -> Dict[str, Any]:
    """
    Validate image channel quality by checking signal distribution.

    Parameters
    ----------
    image : np.ndarray
        Input image array
    channel_name : str
        Name of channel for reporting
    min_nonzero_pct : float
        Minimum expected non-zero percentage for warning

    Returns
    -------
    quality : dict
        Quality metrics including non_zero_pct, mean_intensity, max_intensity,
        and is_sparse flag
    """
    nonzero_pct = 100 * np.count_nonzero(image) / image.size
    mean_intensity = image.mean()
    max_intensity = image.max()
    is_sparse = nonzero_pct < min_nonzero_pct

    quality = {
        'channel_name': channel_name,
        'non_zero_pct': nonzero_pct,
        'mean_intensity': mean_intensity,
        'max_intensity': max_intensity,
        'is_sparse': is_sparse
    }

    print(f"{channel_name}:")
    print(f"  Non-zero pixels: {nonzero_pct:.2f}%")
    print(f"  Mean intensity: {mean_intensity:.4f}")
    print(f"  Max intensity: {max_intensity}")

    if is_sparse:
        print(f"  WARNING: Very sparse signal ({nonzero_pct:.2f}% non-zero)")
        print(f"  Consider checking if correct channel is selected")
        if min_nonzero_pct > 1.0:
            print(f"  Typical channel should have >{min_nonzero_pct:.0f}% non-zero pixels")

    return quality


def preprocess_channel(image: np.ndarray,
                       config,
                       channel_name: str = "Channel") -> np.ndarray:
    """
    Apply full preprocessing pipeline to a single channel.

    Parameters
    ----------
    image : np.ndarray
        Input image array
    config : PreprocessingConfig
        Preprocessing configuration
    channel_name : str
        Name of channel for logging

    Returns
    -------
    preprocessed : np.ndarray
        Preprocessed image array
    """
    print(f"Preprocessing {channel_name.lower()}...")

    # Normalize
    if config.normalize:
        normalized = normalize_image(
            image,
            method=config.normalization_method,
            percentiles=config.normalization_percentiles
        )
        print("  Normalized")
    else:
        normalized = image.astype(np.float32)

    # Apply Gaussian filter
    filtered = apply_gaussian_filter(normalized, sigma=config.gaussian_sigma)
    print("  Gaussian filtered")

    # Resample to isotropic
    if config.resample_to_isotropic:
        current_spacing = (config.anisotropy, 1.0, 1.0)
        preprocessed, new_spacing = resample_to_isotropic(
            filtered,
            current_spacing=current_spacing
        )
        print("  Resampled to isotropic")
    else:
        preprocessed = filtered

    print(f"{channel_name} preprocessing complete: {preprocessed.shape}")
    return preprocessed
