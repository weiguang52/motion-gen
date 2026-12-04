"""Validate TACD's native 22-body FK and export its direct XYZ without mesh LBS."""
import numpy as np
from serve.hymotion_export import PARENTS, export_chunk


def export_tacd(joints, rot6d, transl, template, parents, text, meta):
    joints=np.asarray(joints,dtype=np.float32)
    rot6d=np.asarray(rot6d)
    transl=np.asarray(transl)
    n=len(joints)
    if joints.shape!=(n,22,3) or rot6d.shape!=(n,22,6) or transl.shape!=(n,3):
        raise ValueError('TACD output shape mismatch')
    if not all(np.isfinite(x).all() for x in (joints,rot6d,transl)):
        raise ValueError('Nonfinite TACD output')
    template=np.asarray(template,dtype=np.float32)
    if template.shape!=(22,3) or not np.array_equal(parents,PARENTS):
        raise ValueError('TACD skeleton mismatch')
    # Upstream TACD FK uses root=transl (template[0] is not added).
    root_relative_template=template-template[0]
    chunk=export_chunk(rot6d,transl,root_relative_template,parents,text,meta)
    expected=np.asarray(chunk['motion']).transpose(2,0,1)
    error=float(np.max(np.abs(expected-joints)))
    if error>1e-4:
        raise ValueError('TACD direct joints/FK mismatch: '+str(error))
    meta['fk_reference_max_abs_m']=error
    chunk.update(backend='tacd_hymotion_lite',variant='TACD-HY-Motion-Lite-8step',
                 motion=joints.transpose(1,2,0).tolist(),native_rot6d=rot6d.tolist())
    chunk['robot']['root_pos']=joints[:,0].tolist()
    chunk['source_metadata']=dict(skeleton='TACD fixed22 SMPL-H body order',
        parents=PARENTS.tolist(),rest_joints=root_relative_template.tolist(),
        rotation_6d_convention='first two columns interleaved',
        translation_semantics='joints already include transl once; root=transl',
        mesh_decode=False,postprocessing='none: official TACD decode; no floor alignment',
        predicted_finger_motion=False,continuation_supported=False)
    return chunk
