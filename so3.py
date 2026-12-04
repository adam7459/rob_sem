#!/usr/bin/env python
#
# Copyright (c) CTU -- All Rights Reserved
# Created on: 2023-07-4
#     Author: Vladimir Petrik <vladimir.petrik@cvut.cz>
#

"""Module for representing 3D rotation."""

from __future__ import annotations
import numpy as np
from numpy.typing import ArrayLike


class SO3:
    """This class represents an SO3 rotations internally represented by rotation
    matrix."""

    def __init__(self, rotation_matrix: ArrayLike | None = None) -> None:
        """Creates a rotation transformation from rot_vector."""
        super().__init__()
        self.rot: np.ndarray = (
            np.asarray(rotation_matrix) if rotation_matrix is not None else np.eye(3)
        )

    @staticmethod
    def exp(rot_vector: ArrayLike) -> SO3:
        """Compute SO3 transformation from a given rotation vector, i.e. exponential
        representation of the rotation."""
        v = np.asarray(rot_vector)
        assert v.shape == (3,)
        
        theta = np.linalg.norm(v)

        w_norm = v/theta
        
        skew_symmetric = np.array([
                                [0, -w_norm[2], w_norm[1]],
                                [w_norm[2], 0, -w_norm[0]],
                                [-w_norm[1], w_norm[0], 0]
                                ])
        t = SO3()
        t.rot = np.eye(3) + np.sin(theta) * skew_symmetric + (1 - np.cos(theta)) * (skew_symmetric @ skew_symmetric)
        #print(t.rot)
        # todo HW01: implement Rodrigues' formula, t.rot = ...
        # done
        return t

    def log(self) -> np.ndarray:
        """Compute rotation vector from this SO3"""
        # todo HW01: implement computation of rotation vector from this SO3
        v = np.zeros(3)
        if np.allclose(self.rot, np.eye(3)):
            return v
        
        
        
        tr_R = 0
        for i in range(3):
            tr_R += self.rot[i][i]

        if tr_R == -1:
            theta = np.pi
            if self.rot[2][2] != -1:
                v = np.array([self.rot[0][2],self.rot[1][2],1+self.rot[2][2]])
                v = v*(1/np.sqrt(2*(1+self.rot[2][2])))

            if self.rot[1][1] != -1:
                v = np.array([self.rot[0][1],1+self.rot[1][1],self.rot[2][1]])
                v = v*(1/np.sqrt(2*(1+self.rot[1][1])))

            if self.rot[0][0] != -1:
                v = np.array([1+self.rot[0][0],self.rot[1][0],self.rot[2][0]])
                v = v*(1/np.sqrt(2*(1+self.rot[0][0])))

            return v*theta


        theta = np.arccos((1/2)*(tr_R-1))
        w_norm = (1/(2*np.sin(theta)))*(self.rot-self.inverse().rot)
        
        v[0] = w_norm[2][1]
        v[1] = w_norm[0][2]
        v[2] = w_norm[1][0]       
        
        v = v*theta
               
        return v

    def __mul__(self, other: SO3) -> SO3:
        """Compose two rotations, i.e., self * other"""
        # todo: HW01: implement composition of two rotation.
        # done
        return SO3(self.rot @ other.rot)

    def inverse(self) -> SO3:
        """Return inverse of the transformation."""
        # todo: HW01: implement inverse, do not use np.linalg.inverse()
        # done
        return SO3(np.transpose(self.rot))

    def act(self, vector: ArrayLike) -> np.ndarray:
        """Rotate given vector by this transformation."""
        v = np.asarray(vector)
        assert v.shape == (3,)
        return self.rot @ v

    def __eq__(self, other: SO3) -> bool:
        """Returns true if two transformations are almost equal."""
        return np.allclose(self.rot, other.rot)

    @staticmethod
    def rx(angle: float) -> SO3:
        """Return rotation matrix around x axis."""
        c = np.cos(angle)
        s = np.sin(angle)

        return SO3([
            [1, 0, 0],
            [0, c, -s],
            [0, s, c]
        ])


    @staticmethod
    def ry(angle: float) -> SO3:
        """Return rotation matrix around y axis."""
        c = np.cos(angle)
        s = np.sin(angle)

        return SO3([
            [c, 0, s],
            [0, 1, 0],
            [-s, 0, c]
        ])


    @staticmethod
    def rz(angle: float) -> SO3:
        """Return rotation matrix around z axis."""
        c = np.cos(angle)
        s = np.sin(angle)

        return SO3([
            [c, -s, 0],
            [s, c, 0],
            [0, 0, 1]
        ])

    @staticmethod
    def from_quaternion(q: ArrayLike) -> SO3:
        """Compute rotation from quaternion in a form [qx, qy, qz, qw]."""
        # todo: HW1opt: implement from quaternion
        raise NotImplementedError("From quaternion needs to be implemented")

    def to_quaternion(self) -> np.ndarray:
        """Compute quaternion from self."""
        # todo: HW1opt: implement to quaternion
        raise NotImplementedError("To quaternion needs to be implemented")

    @staticmethod
    def from_angle_axis(angle: float, axis: ArrayLike) -> SO3:
        """Compute rotation from angle axis representation."""
        # todo: HW1opt: implement from angle axis
        raise NotImplementedError("Needs to be implemented")

    def to_angle_axis(self) -> tuple[float, np.ndarray]:
        """Compute angle axis representation from self."""
        # todo: HW1opt: implement to angle axis
        raise NotImplementedError("Needs to be implemented")

    @staticmethod
    def from_euler_angles(angles: ArrayLike, seq: list[str]) -> SO3:
        """Compute rotation from euler angles defined by a given sequence.
        angles: is a three-dimensional array of angles
        seq: is a list of axis around which angles rotate, e.g. 'xyz', 'xzx', etc.
        """
        # todo: HW1opt: implement from euler angles
        raise NotImplementedError("Needs to be implemented")

    def __hash__(self):
        return id(self)
