#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Dec 11 12:39:29 2024

@author: noone
"""

import numpy as np
from mpl_toolkits import mplot3d
import matplotlib.pyplot as plt
import math
import numpy.linalg as LA
from scipy.linalg import expm
from scipy.linalg import logm
from matplotlib.colors import LinearSegmentedColormap
from tqdm import tqdm
from scipy import linalg
import scipy.integrate
import itertools
import plotly.graph_objects as go
from matplotlib import cm
from matplotlib.ticker import LinearLocator


class Floquet_driving_M:
    def __init__(self, d, l, M, B, a1, q1, q2, T, o, m1, m2, m3, m4):
        self.d, self.l, self.M, self.B, self.a1, self.q1, self.q2, self.T, self.o = d, l, M, B, a1, q1, q2, T, o
        self.m1, self.m2 = m1, m2
        self.m3 = m3
        self.m4 = m4

    def H_0_M(self, kx, ky, kz, B_o, M):
        s_0 = np.array([[complex(1, 0), complex(0, 0)],
                        [complex(0, 0), complex(1, 0)]])

        s_x = np.array([[complex(0, 0), complex(1, 0)],
                        [complex(1, 0), complex(0, 0)]])

        s_y = np.array([[complex(0, 0), complex(0, -1)],
                        [complex(0, 1), complex(0, 0)]])

        s_z = np.array([[complex(1, 0), complex(0, 0)],
                        [complex(0, 0), complex(-1, 0)]])

        t0_sx = np.kron(s_0, s_x)

        t0_sy = np.kron(s_0, s_y)

        t0_sz = np.kron(s_0, s_z)

        tx_sx = np.kron(s_x, s_x)

        tx_sy = np.kron(s_x, s_y)

        tx_sz = np.kron(s_x, s_z)

        tx_s0 = np.kron(s_x, s_0)

        ty_s0 = np.kron(s_y, s_0)

        ty_sx = np.kron(s_y, s_x)

        ty_sy = np.kron(s_y, s_y)

        ty_sz = np.kron(s_y, s_z)

        t0_s0 = np.kron(s_0, s_0)

        tz_s0 = np.kron(s_z, s_0)

        tz_sx = np.kron(s_z, s_x)

        tz_sy = np.kron(s_z, s_y)

        tz_sz = np.kron(s_z, s_z)

        return (math.cos(kx)+math.cos(ky)+math.cos(kz)-M)*tz_s0 + self.l*(math.sin(kx)*tx_sx + math.sin(ky)*tx_sy + math.sin(kz)*tx_sz) + math.sin(self.a1)*(B_o[0]*t0_sx + B_o[1]*t0_sy + B_o[2]*t0_sz) + (math.cos(self.a1))*(B_o[0]*tz_sx + B_o[1]*tz_sy + B_o[2]*tz_sz)+(1j)*(self.d)*(tx_s0)
    
    def pbc_static_real(self,kx_s):
        kxs = np.arange(-np.pi, np.pi + np.pi/kx_s, np.pi/kx_s)
        band = []
        for i in kxs:
            w = LA.eigvals(self.H_0_M(i,0,0, self.B, self.M))
            band.append(w)
        re_band = np.real(np.array(band).flatten())
        im_band = np.imag(np.array(band).flatten())
        plt.scatter(np.repeat(kxs,4), re_band, s= 0.9)
        plt.scatter(np.repeat(kxs,4), im_band, s= 0.9)
        
    
        
    def unitary_OBC_schrodinger_M(self, kx, ky, n):
        return (np.matmul(expm(-1j*self.H_0_OBC_M(kx, ky, self.B, self.m2, n)*self.q2*self.T), (expm(-1j*self.H_0_OBC_M(kx, ky, self.B, self.m1, n)*self.T))))

    

    def square_driving_unitary_M(self, kx, ky, kz):
        return (np.matmul(expm(-1j*self.H_0_M(kx, ky, kz, self.B, self.m2)*self.q2*self.T), (expm(-1j*self.H_0_M(kx, ky, kz, self.B, self.m1)*self.T))))
    
    def contour_plot_real_zero_mode_pbc(self, kx_s, ky_s):
        kxs = np.arange(-np.pi, np.pi + np.pi/kx_s, np.pi/kx_s)
        kys = np.arange(-np.pi, np.pi + np.pi/ky_s, np.pi/ky_s)
        Eigenvalue = np.zeros([len(kxs)*len(kys), 4], dtype = complex)
        for i in range(len(kxs)):
            print(kxs[i])
            for j in range(len(kys)):
                band = []
                w = LA.eigvals(self.square_driving_unitary_M(kxs[i], kys[j], 0))
                band.append(w)
                re_band = np.real(np.array(band)).flatten()
                im_band = np.imag(np.array(band)).flatten()
                re_T = []
                for l in range(len(re_band)):
                    re = -np.arctan(im_band[l]/re_band[l])
                    re_T.append(re)
                re_T = np.abs(np.array(re_T))
                Eigenvalue[int(len(kxs)*i + j),
                                :] = np.sort((re_T).flatten())
                
        x_val = kxs
        y_val = kys
        X, Y = np.meshgrid(y_val, x_val)
        band_matrix = Eigenvalue[:, 0].reshape(len(kxs), len(kys))
        Z = band_matrix
        plt.contourf(X, Y, Z, 50, cmap='nipy_spectral')
        plt.title("T=1.2")
        plt.colorbar()
        plt.show()
        
        
    def contour_plot_real_pi_mode_pbc(self, kx_s, ky_s):
        kxs = np.arange(-np.pi, np.pi + np.pi/kx_s, np.pi/kx_s)
        kys = np.arange(-np.pi, np.pi + np.pi/ky_s, np.pi/ky_s)
        Eigenvalue = np.zeros([len(kxs)*len(kys), 4], dtype = complex)
        for i in range(len(kxs)):
            print(kxs[i])
            for j in range(len(kys)):
                band = []
                w = LA.eigvals(self.square_driving_unitary_M(kxs[i], kys[j], 0))
                band.append(w)
                re_band = np.real(np.array(band)).flatten()
                im_band = np.imag(np.array(band)).flatten()
                re_T = []
                for l in range(len(re_band)):
                    re = -np.arctan(im_band[l]/re_band[l])
                    re_T.append(re)
                re_T = (2/np.pi)*np.array(re_T)
                Eigenvalue[int(len(kxs)*i + j),
                                :] = np.sort((re_T).flatten())
                
        x_val = kxs
        y_val = kys
        X, Y = np.meshgrid(y_val, x_val)
        band_matrix = Eigenvalue[:, 0].reshape(len(kxs), len(kys))
        Z = band_matrix
        plt.contourf(X, Y, Z, 50, cmap='nipy_spectral')
        plt.title("T=1.2")
        plt.colorbar()
        plt.show()
        
    
        

    def QE_RI_PBC(self, kx_s, ky_s, kz_s):
        kxs = np.arange(-np.pi, np.pi + np.pi/kx_s, np.pi/kx_s)
        kys = np.arange(-np.pi, np.pi + np.pi/ky_s, np.pi/ky_s)
        kzs = np.arange(-np.pi, np.pi + np.pi/kz_s, np.pi/kz_s)
        band = []
        for i in kxs:
            print(i)
            for j in kys:
                for k in kzs:
                    w = LA.eigvals(self.square_driving_unitary_M(i, j, k))
                    band.append(w)
        re_band = np.real(band).flatten()
        im_band = np.imag(band).flatten()
        QE_re_T = []
        QE_im_T = []
        for l in range(len(re_band)):
            re = -math.atan2(im_band[l],re_band[l])
            im = 0.5*math.log((re_band[l]**2 + im_band[l]**2))
            QE_re_T.append(re)
            QE_im_T.append(im)
        QE_re_T = np.array(QE_re_T)
        QE_im_T = np.array(QE_im_T)
        plt.scatter(QE_im_T, QE_re_T, s=0.3)

    def QE_vs_k_PBC_M(self, kz_s):
        kzs = np.arange(-np.pi, np.pi + np.pi/kz_s, np.pi/kz_s)
        band = []
        for k in kzs:
            print(k)
            w = LA.eigvals(self.square_driving_unitary_M(k, 0, 0))
            band.append(w)
        re_band = np.real(band).flatten()
        im_band = np.imag(band).flatten()
        QE_re_T = []
        QE_im_T = []
        for l in range(len(re_band)):
            re = -2*np.arctan(im_band[l]/re_band[l])
            im = math.log((re_band[l]**2 + im_band[l]**2))
            QE_re_T.append(re)
            QE_im_T.append(im)
        plt.scatter(np.repeat(kzs, 4), QE_re_T, s=0.3)
        plt.scatter(np.repeat(kzs, 4), QE_im_T, s=0.3)

    

    def abs_QE_vs_k_pbc_M(self, kz_s):
        kzs = np.arange(-np.pi, np.pi + np.pi/kz_s, np.pi/kz_s)
        band = []
        for k in kzs:
            print(k)
            w = LA.eigvals(self.square_driving_unitary_M(k, k, k))
            band.append(w)
        re_band = np.real(band).flatten()
        im_band = np.imag(band).flatten()
        QE_re_T = []
        QE_im_T = []
        for l in range(len(re_band)):
            re = -np.arctan(im_band[l]/re_band[l])
            im = 0.5*math.log(re_band[l]**2 + im_band[l]**2)
            QE_re_T.append(re)
            QE_im_T.append(im)
        QE_re_T = np.array(QE_re_T)
        QE_im_T = np.array(QE_im_T)
        abs_E = []
        for i in range(len(QE_re_T)):
            ab = math.sqrt(QE_re_T[i]**2 + QE_im_T[i]**2)
            abs_E.append(ab)
        abs_E = np.array(abs_E)
        plt.scatter(np.repeat(kzs, 4), abs_E, s=0.3)

    def QE_ri_k_PBC_M(self, kz_s):
        kzs = np.arange(-np.pi, np.pi + np.pi/kz_s, np.pi/kz_s)
        band0, band1, band2, band3 = [], [], [], []
        for k in kzs:
            print(k)
            w = LA.eigvals(self.square_driving_unitary_M(k, 0, 0))
            band0.append(w[0])
            band1.append(w[1])
            band2.append(w[2])
            band3.append(w[3])
        re_band0 = np.real(band0).flatten()
        im_band0 = np.imag(band0).flatten()
        re_band1 = np.real(band1).flatten()
        im_band1 = np.imag(band1).flatten()
        re_band2 = np.real(band2).flatten()
        im_band2 = np.imag(band2).flatten()
        re_band3 = np.real(band3).flatten()
        im_band3 = np.imag(band3).flatten()
        QE_re0_T,  QE_re1_T, QE_re2_T, QE_re3_T = [], [], [], []
        QE_im0_T,  QE_im1_T, QE_im2_T, QE_im3_T = [], [], [], []
        for l in range(len(re_band0)):
            re0 = -np.arctan(im_band0[l]/re_band0[l])
            im0 = 0.5*math.log(re_band0[l]**2 + im_band0[l]**2)
            re1 = -np.arctan(im_band1[l]/re_band1[l])
            im1 = 0.5*math.log(re_band1[l]**2 + im_band1[l]**2)
            re2 = -np.arctan(im_band2[l]/re_band2[l])
            im2 = 0.5*math.log(re_band2[l]**2 + im_band2[l]**2)
            re3 = -np.arctan(im_band3[l]/re_band3[l])
            im3 = 0.5*math.log(re_band3[l]**2 + im_band3[l]**2)
            QE_re0_T.append(re0)
            QE_im0_T.append(im0)
            QE_re1_T.append(re1)
            QE_im1_T.append(im1)
            QE_re2_T.append(re2)
            QE_im2_T.append(im2)
            QE_re3_T.append(re3)
            QE_im3_T.append(im3)
        plt.scatter(QE_im0_T, QE_re0_T, s=0.3)
        plt.scatter(QE_im1_T, QE_re1_T, s=0.3)
        plt.scatter(QE_im2_T, QE_re2_T, s=0.3)
        plt.scatter(QE_im3_T, QE_re3_T, s=0.3)

    def H_0_OBC_M(self, kx, ky, B_o, M, n):
        s_0 = np.array([[complex(1, 0), complex(0, 0)],
                        [complex(0, 0), complex(1, 0)]])

        s_x = np.array([[complex(0, 0), complex(1, 0)],
                        [complex(1, 0), complex(0, 0)]])

        s_y = np.array([[complex(0, 0), complex(0, -1)],
                        [complex(0, 1), complex(0, 0)]])

        s_z = np.array([[complex(1, 0), complex(0, 0)],
                        [complex(0, 0), complex(-1, 0)]])

        t0_sx = np.kron(s_0, s_x)

        t0_sy = np.kron(s_0, s_y)

        t0_sz = np.kron(s_0, s_z)

        tx_sx = np.kron(s_x, s_x)

        tx_sy = np.kron(s_x, s_y)

        tx_sz = np.kron(s_x, s_z)

        tx_s0 = np.kron(s_x, s_0)

        ty_s0 = np.kron(s_y, s_0)

        ty_sx = np.kron(s_y, s_x)

        ty_sy = np.kron(s_y, s_y)

        ty_sz = np.kron(s_y, s_z)

        t0_s0 = np.kron(s_0, s_0)

        tz_s0 = np.kron(s_z, s_0)

        tz_sx = np.kron(s_z, s_x)

        tz_sy = np.kron(s_z, s_y)

        tz_sz = np.kron(s_z, s_z)

        tz = 0.5*(tz_s0 + (1j)*self.l*tx_sz)

        ttz = np.transpose(np.conjugate(tz))

        H_0 = (math.cos(kx)+math.cos(ky)-M)*tz_s0 + self.l*(math.sin(kx)*tx_sx + math.sin(ky)*tx_sy) + math.sin(self.a1) * \
            (B_o[0]*t0_sx + B_o[1]*t0_sy + B_o[2]*t0_sz) + (math.cos(self.a1)) * \
            (B_o[0]*tz_sx + B_o[1]*tz_sy + B_o[2]*tz_sz)+(1j)*(self.d)*(tx_s0)

        e_matrix1 = np.zeros([4 * n, 4 * n], dtype=complex)
        for i in range(n):
            for j in range(4):
                for k in range(4):
                    e_matrix1[4 * i + j][4 * i + k] = H_0[j][k]
            if i < n - 1:
                for j in range(4):
                    for k in range(4):
                        e_matrix1[4 * i + j][4 * (i + 1) + k] = tz[j][k]
                for j in range(4):
                    for k in range(4):
                        e_matrix1[4 * (i + 1) + j][4 * i + k] = ttz[j][k]
        return e_matrix1
    
    def H_obczy_M(self,kx,nz,ny,M):
        s_0 = np.array([[complex(1, 0), complex(0, 0)],
                        [complex(0, 0), complex(1, 0)]])

        s_x = np.array([[complex(0, 0), complex(1, 0)],
                        [complex(1, 0), complex(0, 0)]])

        s_y = np.array([[complex(0, 0), complex(0, -1)],
                        [complex(0, 1), complex(0, 0)]])

        s_z = np.array([[complex(1, 0), complex(0, 0)],
                        [complex(0, 0), complex(-1, 0)]])

        t0_sx = np.kron(s_0, s_x)

        t0_sy = np.kron(s_0, s_y)

        t0_sz = np.kron(s_0, s_z)

        tx_sx = np.kron(s_x, s_x)

        tx_sy = np.kron(s_x, s_y)

        tx_sz = np.kron(s_x, s_z)

        tx_s0 = np.kron(s_x, s_0)

        ty_s0 = np.kron(s_y, s_0)

        ty_sx = np.kron(s_y, s_x)

        ty_sy = np.kron(s_y, s_y)

        ty_sz = np.kron(s_y, s_z)

        t0_s0 = np.kron(s_0, s_0)

        tz_s0 = np.kron(s_z, s_0)

        tz_sx = np.kron(s_z, s_x)

        tz_sy = np.kron(s_z, s_y)

        tz_sz = np.kron(s_z, s_z)
        
        def onsite(kx):
            e_matrix1 = np.zeros([4 * ny, 4 * ny], dtype=complex)
            H_0 = (math.cos(kx)-M)*tz_s0 + self.l*math.sin(kx)*tx_sx + math.sin(self.a1) * \
                (self.B[0]*t0_sx + self.B[1]*t0_sy + self.B[2]*t0_sz) + (math.cos(self.a1)) * \
                (self.B[0]*tz_sx + self.B[1]*tz_sy + self.B[2]*tz_sz)+(1j)*(self.d)*(tx_s0)
            tz = 0.5*(tz_s0 + (1j)*self.l*tx_sz)
            ttz = np.transpose(np.conjugate(tz))
            for i in range(ny):
                for j in range(4):
                    for k in range(4):
                        e_matrix1[4 * i + j][4 * i + k] = H_0[j][k]
                if i < ny - 1:
                    for j in range(4):
                        for k in range(4):
                            e_matrix1[4 * i + j][4 * (i + 1) + k] = tz[j][k]
                    for j in range(4):
                        for k in range(4):
                            e_matrix1[4 * (i + 1) + j][4 * i + k] = ttz[j][k]
            return e_matrix1
        def hm():
            e_matrix2 = np.zeros([4 * ny, 4 * ny], dtype=complex)
            H_1 = (0.5)*(tz_s0 + 1j*tx_sy)
            for i in range(ny):
                for j in range(4):
                    for k in range(4):
                        e_matrix2[4 * i + j][4 * i + k] = H_1[j][k]
            return e_matrix2
        def hm_d():
            e_matrix3 = np.zeros([4 * ny, 4 * ny], dtype=complex)
            H_2 = (0.5)*(tz_s0 - 1j*tx_sy)
            for i in range(ny):
                for j in range(4):
                    for k in range(4):
                        e_matrix3[4 * i + j][4 * i + k] = H_2[j][k]
            return e_matrix3
        final_matrix = np.zeros([4 * ny * nz, 4 * ny * nz], dtype=complex)
        for i in range(nz):
            for j in range(4*ny):
                for k in range(4*ny):
                    final_matrix[4 * ny *i + j][4 * ny* i + k] = onsite(kx)[j][k]
            if i < nz - 1:
                for j in range(4*ny):
                    for k in range(4*ny):
                        final_matrix[4 * ny* i + j][4 * ny* (i + 1) + k] = hm()[j][k]
                for j in range(4*ny):
                    for k in range(4*ny):
                        final_matrix[4 * ny* (i+1) + j][4 * ny* i + k] = hm_d()[j][k]
        return final_matrix
    
    def static_obczx(self,kys,nz, ny):
        ky_s = np.arange(-np.pi, np.pi + np.pi/kys, np.pi/kys)
        band =[]
        IPR = []
        for i in ky_s:
            print(i)
            w, v = LA.eig(self.H_obczy_M(i, nz, ny, self.M))
            band.append(w)
            V_Complex_Conjugate = np.conjugate(v)
            V_square = np.multiply(v, V_Complex_Conjugate)
            IPR_matrix = np.multiply(V_square, V_square)
            for k in range(4*nz*ny):
                a = np.sum(IPR_matrix[:, k])
                IPR.append(a)
        band = np.array(band).flatten()
        re_band = np.real(band)
        im_band = np.imag(band)
        IPR = np.array(IPR)
        cmap = LinearSegmentedColormap.from_list('mycmap', ['blue', 'red'])
        plt.scatter(im_band, re_band, marker='.', s=18,
                    linewidths=0.1, c=IPR, cmap=cmap)
        cbar = plt.colorbar(orientation="vertical")
        cbar.set_label(label="IPR", size=15) 
            
            
            
        
    
    def obcz_static(self,kx_s,n):
        kxs = np.arange(-np.pi, np.pi + np.pi/kx_s, np.pi/kx_s)
        band = []
        IPR = []
        for i in kxs:
            print(i)
            w, v = LA.eig(self.H_0_OBC_M(i,0,self.B, self.M, n))
           
            band.append(w)
            V_Complex_Conjugate = np.conjugate(v)
            V_square = np.multiply(v, V_Complex_Conjugate)
            IPR_matrix = np.multiply(V_square, V_square)
            for k in range(4*n):
                a = np.sum(IPR_matrix[:, k])
                IPR.append(a)
        re_band = np.real(np.array(band)).flatten()
        IPR = np.array(IPR)
        cmap = LinearSegmentedColormap.from_list('mycmap', ['blue', 'red'])
        plt.scatter(np.repeat(kxs,4*n), re_band, marker='.', s=18,
                    linewidths=0.1, c=IPR, cmap=cmap)
        cbar = plt.colorbar(orientation="vertical")
        cbar.set_label(label="IPR", size=15)    

    def H_0_OBC_M_s(self, kx, ky, B_o, M, n):
        s_0 = np.array([[complex(1, 0), complex(0, 0)],
                        [complex(0, 0), complex(1, 0)]])

        s_x = np.array([[complex(0, 0), complex(1, 0)],
                        [complex(1, 0), complex(0, 0)]])

        s_y = np.array([[complex(0, 0), complex(0, -1)],
                        [complex(0, 1), complex(0, 0)]])

        s_z = np.array([[complex(1, 0), complex(0, 0)],
                        [complex(0, 0), complex(-1, 0)]])

        t0_sx = np.kron(s_0, s_x)

        t0_sy = np.kron(s_0, s_y)

        t0_sz = np.kron(s_0, s_z)

        tx_sx = np.kron(s_x, s_x)

        tx_sy = np.kron(s_x, s_y)

        tx_sz = np.kron(s_x, s_z)

        tx_s0 = np.kron(s_x, s_0)

        ty_s0 = np.kron(s_y, s_0)

        ty_sx = np.kron(s_y, s_x)

        ty_sy = np.kron(s_y, s_y)

        ty_sz = np.kron(s_y, s_z)

        t0_s0 = np.kron(s_0, s_0)

        tz_s0 = np.kron(s_z, s_0)

        tz_sx = np.kron(s_z, s_x)

        tz_sy = np.kron(s_z, s_y)

        tz_sz = np.kron(s_z, s_z)

        tz = 0.5*(tz_s0 + (1j)*self.l*tx_sz)

        ttz = np.transpose(np.conjugate(tz))

        H_0 = (math.cos(kx)+math.cos(ky)-M)*tz_s0 + self.l*(math.sin(kx)*tx_sx + math.sin(ky)*tx_sy) + math.sin(self.a1) * \
            (B_o[0]*t0_sx + B_o[1]*t0_sy + B_o[2]*t0_sz) + (math.cos(self.a1)) * \
            (B_o[0]*tz_sx + B_o[1]*tz_sy + B_o[2]*tz_sz)+(1j)*(self.d)*(tx_s0)

        e_matrix1 = np.zeros([4 * n, 4 * n], dtype=complex)
        for i in range(n):
            for j in range(4):
                for k in range(4):
                    e_matrix1[4 * i + j][4 * i + k] = H_0[j][k]
            if i < n - 1:
                for j in range(4):
                    for k in range(4):
                        e_matrix1[4 * i + j][4 * (i + 1) + k] = tz[j][k]
                for j in range(4):
                    for k in range(4):
                        e_matrix1[4 * (i + 1) + j][4 * i + k] = ttz[j][k]
        return e_matrix1

    def unitary_OBC_schrodinger_M_s(self, kx, ky, n):
        return (np.matmul(expm(-1j*self.H_0_OBC_M_s(kx, ky, self.B, self.m2, n)*self.q2*self.T), (expm(-1j*self.H_0_OBC_M_s(kx, ky, self.B, self.m1, n)*self.T))))

    def unitary_spectrum_obcz(self, kx_s, ky_s, n):
        kxs = np.arange(-np.pi, np.pi + np.pi/kx_s, np.pi/kx_s)
        kys = np.arange(-np.pi, np.pi + np.pi/ky_s, np.pi/ky_s)
        band, IPR = [], []
        k_arr = []
        for i in kxs:
            print(i)
            for j in kys:
                w, v = LA.eig(self.unitary_OBC_schrodinger_M(i, j, n))
                k_arr.append([i, j])
                band.append(w)
                V_Complex_Conjugate = np.conjugate(v)
                V_square = np.multiply(v, V_Complex_Conjugate)
                IPR_matrix = np.multiply(V_square, V_square)
                for k in range(4*n):
                    a = np.sum(IPR_matrix[:, k])
                    IPR.append(a)
        re_band = np.real(np.array(band)).flatten()
        im_band = np.imag(np.array(band)).flatten()
        IPR = np.array(IPR)
        K = []
        for p in k_arr:
            for e in range(4*n):
                K.append(p)
        cmap = LinearSegmentedColormap.from_list('mycmap', ['blue', 'red'])
        plt.title("n=50")
        plt.scatter(im_band, re_band, marker='.', s=18,
                    linewidths=0.1, c=IPR, cmap=cmap)
        cbar = plt.colorbar(orientation="vertical")
        cbar.set_label(label="IPR", size=15)
        
        
    def unitary_spectrum_obcz_2(self, kx_s, ky_s, n):
        kxs = np.arange(-np.pi, np.pi + np.pi/kx_s, np.pi/kx_s)
        kys = np.arange(-np.pi, np.pi + np.pi/ky_s, np.pi/ky_s)
        band, IPR = [], []
        k_arr = []
        for i in kxs:
            print(i)
            for j in kys:
                A1 = np.matmul(self.unitary_OBC_schrodinger_M(i, j, n),self.unitary_OBC_schrodinger_M(i, j, n))
                w, v = LA.eig(A1)
                k_arr.append([i, j])
                band.append(w)
                V_Complex_Conjugate = np.conjugate(v)
                V_square = np.multiply(v, V_Complex_Conjugate)
                IPR_matrix = np.multiply(V_square, V_square)
                for k in range(4*n):
                    a = np.sum(IPR_matrix[:, k])
                    IPR.append(a)
        re_band = np.real(np.array(band)).flatten()
        im_band = np.imag(np.array(band)).flatten()
        IPR = np.array(IPR)
        K = []
        for p in k_arr:
            for e in range(4*n):
                K.append(p)
        cmap = LinearSegmentedColormap.from_list('mycmap', ['blue', 'red'])
        plt.scatter(im_band, re_band, marker='.', s=18,
                    linewidths=0.1, c=IPR, cmap=cmap)
        cbar = plt.colorbar(orientation="vertical")
        cbar.set_label(label="IPR", size=15)

    def unitay_spectrum_pbc(self, kx_s, ky_s, kz_s):
        kxs = np.arange(-np.pi, np.pi + np.pi/kx_s, np.pi/kx_s)
        kys = np.arange(-np.pi, np.pi + np.pi/ky_s, np.pi/ky_s)
        kzs = np.arange(-np.pi, np.pi + np.pi/kz_s, np.pi/kz_s)
        band = []
        for i in kxs:
            print(i)
            for j in kys:
                for k in kzs:
                    w = LA.eigvals(self.square_driving_unitary_M(i, j, k))
                    band.append(w)
        re_band = np.real(np.array(band)).flatten()
        im_band = np.imag(np.array(band)).flatten()
        plt.scatter(im_band, re_band, s=0.3)

    def unitary_pbc(self, kx_s, ky_s, kz_s):
        kxs = np.arange(-np.pi, np.pi + np.pi/kx_s, np.pi/kx_s)
        kys = np.arange(-np.pi, np.pi + np.pi/ky_s, np.pi/ky_s)
        kzs = np.arange(-np.pi, np.pi + np.pi/kz_s, np.pi/kz_s)
        band = []
        for i in kxs:
            print(i)
            for j in kys:
                for k in kzs:
                    A = self.square_driving_unitary_M(i, j, k)
                    w = LA.eigvals(A)
                    band.append(w)
        re_band = np.real(np.array(band)).flatten()
        im_band = np.imag(np.array(band)).flatten()
        plt.scatter(im_band, re_band, s=0.3)
        
    def unitary_pbc_kx(self, kx_s):
        kxs = np.arange(-np.pi, np.pi + np.pi/kx_s, np.pi/kx_s)
        band = []
        for i in kxs:
            print(i)
            A = self.square_driving_unitary_M(i, 0, 0)
                             
            w = LA.eigvals(A)
            band.append(w)
        re_band = np.real(np.array(band)).flatten()
        im_band = np.imag(np.array(band)).flatten()
        plt.scatter(im_band, re_band, s=0.3)
        

    def E_vs_k_band_OBC_schrodinger(self, kz_s, n):

        kzs = np.arange(-np.pi, np.pi + np.pi/kz_s, np.pi/kz_s)
        band, IPR = [], []
        for k in kzs:
            print(k)
            w, v = LA.eig(self.unitary_OBC_schrodinger_M(k, 0, n))
            band.append(w)
            V_Complex_Conjugate = np.conjugate(v)
            V_square = np.multiply(v, V_Complex_Conjugate)
            IPR_matrix = np.multiply(V_square, V_square)
            for k in range(4*n):
                a = np.sum(IPR_matrix[:, k])
                IPR.append(a)
        re_band = np.real(np.array(band)).flatten()
        im_band = np.imag(np.array(band)).flatten()
        QE_re_T = []
        QE_im_T = []
        for l in range(len(re_band)):
            re = -np.arctan(im_band[l]/re_band[l])
            im = 0.5*math.log(re_band[l]**2 + im_band[l]**2)
            QE_re_T.append(re)
            QE_im_T.append(im)
        QE_re_T = np.array(QE_re_T)
        QE_im_T = np.array(QE_im_T)
        IPR = np.array(IPR)
        cmap = LinearSegmentedColormap.from_list('mycmap', ['blue', 'red'])
        plt.scatter(np.repeat(kzs, 4*n), QE_re_T, marker='.',
                    s=18, linewidths=0.1, c=IPR, cmap=cmap)
        cbar = plt.colorbar(orientation="vertical")
        cbar.set_label(label="IPR", size=15)

    def abs_E_vs_k_band_OBC_schrodinger(self, kz_s, n):

        kzs = np.arange(-np.pi, np.pi + np.pi/kz_s, np.pi/kz_s)
        band, IPR = [], []
        for k in kzs:
            print(k)
            w, v = LA.eig(self.unitary_OBC_schrodinger_M_s(k, -k, n))
            band.append(w)
            V_Complex_Conjugate = np.conjugate(v)
            V_square = np.multiply(v, V_Complex_Conjugate)
            IPR_matrix = np.multiply(V_square, V_square)
            for k in range(4*n):
                a = np.sum(IPR_matrix[:, k])
                IPR.append(a)
        re_band = np.real(np.array(band)).flatten()
        im_band = np.imag(np.array(band)).flatten()
        QE_re_T = []
        QE_im_T = []
        for l in range(len(re_band)):
            re = -np.arctan(im_band[l]/re_band[l])
            im = 0.5*math.log(re_band[l]**2 + im_band[l]**2)
            QE_re_T.append(re)
            QE_im_T.append(im)
        QE_re_T = np.array(QE_re_T)
        QE_im_T = np.array(QE_im_T)
        abs_E = []
        for i in range(len(QE_re_T)):
            ab = math.sqrt(QE_re_T[i]**2 + QE_im_T[i]**2)
            abs_E.append(ab)
        abs_E = np.array(abs_E)
        IPR = np.array(IPR)
        cmap = LinearSegmentedColormap.from_list('mycmap', ['blue', 'red'])
        # plt.scatter(QE_re_T,QE_im_T, marker= '.', s=18, linewidths = 0.1, c=IPR, cmap=cmap)
        plt.scatter(np.repeat(kzs, 4*n), abs_E, marker='.',
                    s=18, linewidths=0.1, c=IPR, cmap=cmap)
        cbar = plt.colorbar(orientatioen="vertical")
        cbar.set_label(label="IPR", size=15)

    def Re_vs_Im_surfacebands_unitary_squareM(self, kx_s, ky_s, n):
        kxs = np.arange(-np.pi, np.pi + np.pi/kx_s, np.pi/kx_s)
        kys = np.arange(-np.pi, np.pi + np.pi/ky_s, np.pi/ky_s)
        band = []
        IPR = []
        for i in kxs:
            print(i)
            for j in kys:

                w, v = LA.eig((self.unitary_OBC_schrodinger_M(i, j, n)))
                band.append(w)
                V_Complex_Conjugate = np.conjugate(v)
                V_square = np.multiply(v, V_Complex_Conjugate)
                IPR_matrix = np.multiply(V_square, V_square)
                for k in range(4*n):
                    a = np.sum(IPR_matrix[:, k])
                    IPR.append(a)
        band = np.array(band).flatten()
        re_band = np.real(band)
        im_band = np.imag(band)
        re_T = []
        im_T = []
        for l in range(len(re_band)):
            re = -math.atan2(im_band[l],re_band[l])
            im = (0.5)*math.log((re_band[l]**2 + im_band[l]**2))
            re_T.append(re)
            im_T.append(im)
        re_T = np.array(re_T)
        im_T = np.array(im_T)
        IPR = np.array(IPR)
        cmap = LinearSegmentedColormap.from_list('mycmap', ['blue', 'red'])
        plt.title("n=30")
        plt.scatter(im_T, re_T, marker='.', s=18,
                    linewidths=0.1, c=IPR, cmap=cmap)
        cbar = plt.colorbar(orientation="vertical")
        cbar.set_label(label="IPR", size=15)

    def contour_plot_ETI(self, kx_s, ky_s, n):
        kxs = np.arange(-np.pi, np.pi + np.pi/kx_s, np.pi/kx_s)
        kys = np.arange(-np.pi, np.pi + np.pi/ky_s, np.pi/ky_s)
        real_Eigenvalue = np.zeros([len(kxs)*len(kys)], dtype=complex)
        for i in range(len(kxs)):
            print(kxs[i])
            for j in range(len(kys)):
                w = LA.eigvals(self.H_0_OBC_M(i, j, self.B, self.M, n))
                real_Eigenvalue[int(len(kxs)*i + j)] = np.sort(abs(w))[0]
        x_val = kxs
        y_val = kys
        X, Y = np.meshgrid(y_val, x_val)
        band_matrix = real_Eigenvalue[:, 0].reshape(len(kxs), len(kys))
        Z = band_matrix
        plt.contourf(X, Y, Z, 50, cmap='nipy_spectral')

    def contour_plot_pbc_real_minus_pi_mode(self, kx_s, ky_s):
        kxs = np.arange(-np.pi, np.pi + np.pi/kx_s, np.pi/kx_s)
        kys = np.arange(-np.pi, np.pi + np.pi/ky_s, np.pi/ky_s)
        real_Eigenvalue = np.zeros([len(kxs)*len(kys), 4], dtype=complex)
        for i in range(len(kxs)):
            print(kxs[i])
            for j in range(len(kys)):
                w = LA.eigvals(self.square_driving_unitary_M(i, j, 0))
                re_band = np.real(np.array(w)).flatten()
                im_band = np.imag(np.array(w)).flatten()
                re_T = []
                for l in range(len(re_band)):
                    re = -np.arctan(im_band[l]/re_band[l])
                    re_T.append(re)
                real_Eigenvalue[int(
                    len(kxs)*i + j), :] = np.sort((2/np.pi)*np.real(np.array(re_T)).flatten())
        x_val = kxs
        y_val = kys
        X, Y = np.meshgrid(y_val, x_val)
        band_matrix = real_Eigenvalue[:, 0].reshape(len(kxs), len(kys))
        Z = band_matrix
        plt.contourf(X, Y, Z, 50, cmap='nipy_spectral')
        plt.title("minus pi mode PBC kx ky")
        plt.colorbar()
        plt.show()

    def contour_plot_real_minus_pi_mode(self, kx_s, ky_s, n):
        kxs = np.arange(-np.pi, np.pi + np.pi/kx_s, np.pi/kx_s)
        kys = np.arange(-np.pi, np.pi + np.pi/ky_s, np.pi/ky_s)
        real_Eigenvalue = np.zeros([len(kxs)*len(kys), 4*n], dtype=complex)
        for i in range(len(kxs)):
            print(kxs[i])
            for j in range(len(kys)):
                band = []
                w = LA.eigvals(
                    self.unitary_OBC_schrodinger_M(kxs[i], kys[j], n))
                band.append(w)
                re_band = np.real(np.array(band)).flatten()
                im_band = np.imag(np.array(band)).flatten()
                re_T = []
                im_T = []
                for l in range(len(re_band)):
                    re = -np.arctan(im_band[l]/re_band[l])
                    im = 0.5*math.log(re_band[l]**2 + im_band[l]**2)
                    re_T.append(re)
                    im_T.append(im)
                re_T = np.array(re_T)
                im_T = np.array(im_T)
                re_T_s = np.sort(re_T)
                im_T_s = []
                for k in range(len(re_T)):
                    s = 0.0002
                    index = np.where(np.logical_and(
                        re_T >= re_T_s[k] - s, re_T <= re_T_s[k] + s))
                    im_s = im_T[index]
                    im_T_s.append(im_s)
                im_T_s = np.array(im_T_s)
                abs_E = []
                for p in range(len(re_T_s)):
                    ab = math.sqrt(re_T_s[p]**2 + im_T_s[p][0]**2)
                    abs_E.append(ab)
                abs_E = np.array(abs_E)
                real_Eigenvalue[int(len(kxs)*i + j), :] = abs_E
        x_val = kxs
        y_val = kys
        X, Y = np.meshgrid(y_val, x_val)
        band_matrix = real_Eigenvalue[:, 0].reshape(len(kxs), len(kys))
        Z = band_matrix
        plt.contourf(X, Y, Z, 50, cmap='nipy_spectral')
        plt.title("minus pi mode")
        plt.colorbar()
        plt.show()

    def contour_plot_real_plus_pi_mode(self, kx_s, ky_s, n):
        kxs = np.arange(-np.pi, np.pi + np.pi/kx_s, np.pi/kx_s)
        kys = np.arange(-np.pi, np.pi + np.pi/ky_s, np.pi/ky_s)
        real_Eigenvalue = np.zeros([len(kxs)*len(kys), 4*n], dtype=complex)
        for i in range(len(kxs)):
            print(kxs[i])
            for j in range(len(kys)):
                band = []
                w = LA.eigvals(
                    self.unitary_OBC_schrodinger_M(kxs[i], kys[j], n))
                band.append(w)
                re_band = np.real(np.array(band)).flatten()
                im_band = np.imag(np.array(band)).flatten()
                re_T = []
                for l in range(len(re_band)):
                    re = -np.arctan(im_band[l]/re_band[l])
                    re_T.append(re)
                real_Eigenvalue[int(
                    len(kxs)*i + j), :] = np.sort((2/np.pi)*np.real(np.array(re_T)).flatten())
        x_val = kxs
        y_val = kys
        X, Y = np.meshgrid(y_val, x_val)
        band_matrix = real_Eigenvalue[:, 0].reshape(len(kxs), len(kys))
        Z = band_matrix
        plt.contourf(X, Y, Z, 50, cmap='nipy_spectral')
        plt.title("T=0.3")
        plt.colorbar()
        plt.show()

    def contour_plot_real_zero_mode(self, kx_s, ky_s, n):
        kxs = np.arange(-np.pi, np.pi + np.pi/kx_s, np.pi/kx_s)
        kys = np.arange(-np.pi, np.pi + np.pi/ky_s, np.pi/ky_s)
        real_Eigenvalue = np.zeros([len(kxs)*len(kys), 4*n], dtype=complex)
        for i in range(len(kxs)):
            print(kxs[i])
            for j in range(len(kys)):
                band = []
                w = LA.eigvals(
                    self.unitary_OBC_schrodinger_M(kxs[i], kys[j], n))
                band.append(w)
                re_band = np.real(np.array(band)).flatten()
                im_band = np.imag(np.array(band)).flatten()
                re_T = []
                im_T = []
                for l in range(len(re_band)):
                    re = -np.arctan(im_band[l]/re_band[l])
                    re_T.append(re)
                    # im = 0.5*math.log(re_band[l]**2 + im_band[l]**2)
                    # im_T.append(im)
                re_T = np.abs(np.array(re_T))
                # im_T = np.array(im_T)
                # abs_E = []
                # for k in range(len(re_T)):
                #     ab = math.sqrt(re_T[k]**2 + im_T[k]**2)
                #     abs_E.append(ab)
                # abs_E = np.array(abs_E)

                real_Eigenvalue[int(len(kxs)*i + j),
                                :] = np.sort((re_T).flatten())
        x_val = kxs
        y_val = kys
        X, Y = np.meshgrid(y_val, x_val)
        band_matrix = real_Eigenvalue[:, 0].reshape(len(kxs), len(kys))
        Z = band_matrix
        plt.contourf(X, Y, Z, 50, cmap='nipy_spectral')
        plt.title("T = 0.9")
        plt.colorbar()
        plt.show()

    def contour_plot_imag_minimum(self, kx_s, ky_s, n):
        kxs = np.arange(-np.pi, np.pi + np.pi/kx_s, np.pi/kx_s)
        kys = np.arange(-np.pi, np.pi + np.pi/ky_s, np.pi/ky_s)
        real_Eigenvalue = np.zeros([len(kxs)*len(kys), 4*n], dtype=complex)
        for i in range(len(kxs)):
            print(kxs[i])
            for j in range(len(kys)):
                band = []
                w = LA.eigvals(
                    self.unitary_OBC_schrodinger_M(kxs[i], kys[j], n))
                band.append(w)
                re_band = np.real(np.array(band)).flatten()
                im_band = np.imag(np.array(band)).flatten()

                im_T = []
                for l in range(len(re_band)):
                    im = 0.5*math.log(re_band[l]**2 + im_band[l]**2)
                    im_T.append(im)
                real_Eigenvalue[int(len(kxs)*i + j),
                                :] = np.sort(np.real(np.array(im_T)).flatten())
        x_val = kxs
        y_val = kys
        X, Y = np.meshgrid(y_val, x_val)
        band_matrix = real_Eigenvalue[:, 4*n-1].reshape(len(kxs), len(kys))
        Z = band_matrix
        plt.contourf(X, Y, Z, 50, cmap='nipy_spectral')
        plt.title("imaginary maxima")
        plt.colorbar()
        plt.show()

    def logical_matrix(self, n):

        lm = []
        lm_om, lm_ty, lm_tty, lm_tz, lm_ttz = "om", "ty", "tty", "tz", "ttz"
        z_counter = int(np.sqrt(n)) - 1
        counter = 0
        layer_size = int(np.sqrt(n))

        for i in range(n):
            lmr = []
            for j in range(n):
                lmr.append("0")
            lm.append(lmr)

        for i in range(n - 1):
            for j in range(n - 1):
                if i == j:

                    if counter < z_counter:
                        lm[i][j + 1] = lm_tty
                        lm[i + 1][j] = lm_ty
                        counter = counter + 1
                    else:
                        lm[i][j + 1] = "0"
                        lm[i + 1][j] = "0"
                        counter = 0
                    if i < n - layer_size:
                        lm[i][j + layer_size] = lm_tz
                        lm[i + layer_size][j] = lm_ttz

        for i in range(n):
            for j in range(n):
                if i == j:
                    lm[i][j] = lm_om

        return np.array(lm)

    def get_matrix(self, kx, n, B_o, m):
        s_0 = np.array([[complex(1, 0), complex(0, 0)],
                        [complex(0, 0), complex(1, 0)]])

        s_x = np.array([[complex(0, 0), complex(1, 0)],
                        [complex(1, 0), complex(0, 0)]])

        s_y = np.array([[complex(0, 0), complex(0, -1)],
                        [complex(0, 1), complex(0, 0)]])

        s_z = np.array([[complex(1, 0), complex(0, 0)],
                        [complex(0, 0), complex(-1, 0)]])

        t0_sx = np.kron(s_0, s_x)

        t0_sy = np.kron(s_0, s_y)

        t0_sz = np.kron(s_0, s_z)

        tx_sx = np.kron(s_x, s_x)

        tx_sy = np.kron(s_x, s_y)

        tx_sz = np.kron(s_x, s_z)

        tx_s0 = np.kron(s_x, s_0)

        ty_s0 = np.kron(s_y, s_0)

        ty_sx = np.kron(s_y, s_x)

        ty_sy = np.kron(s_y, s_y)

        ty_sz = np.kron(s_y, s_z)

        t0_s0 = np.kron(s_0, s_0)

        tz_s0 = np.kron(s_z, s_0)

        tz_sx = np.kron(s_z, s_x)

        tz_sy = np.kron(s_z, s_y)

        tz_sz = np.kron(s_z, s_z)
        onsite_matrix = (math.cos(kx)-m)*tz_s0 + self.l*(math.sin(kx)*tx_sx) + math.sin(self.a1)*(
            B_o[0]*t0_sx + B_o[1]*t0_sy + B_o[2]*t0_sz) + (math.cos(self.a1))*(B_o[0]*tz_sx + B_o[1]*tz_sy + B_o[2]*tz_sz)+(1j)*(self.d)*(tx_s0)
        tz = 0.5*(tz_s0 + (1j)*self.l*tx_sz)
        ttz = np.transpose(np.conjugate(tz))
        ty = 0.5*(tz_s0 + (1j)*self.l*tx_sy)
        tty = np.transpose(np.conjugate(ty))
        if np.square(int(np.sqrt(n))) != n:
            print("matrix size is not valid")
        else:
            om = onsite_matrix
            lm = self.logical_matrix(n)
            pm = np.zeros([4 * n, 4 * n], dtype=complex)
            lm_om, lm_tx, lm_ttx, lm_tz, lm_ttz = "om", "tx", "ttx", "tz", "ttz"
            for i in range(n):
                for j in range(n):
                    for k in range(4):
                        for l in range(4):
                            if lm[i][j] == lm_om:
                                pm[i * 4 + k][j * 4 + l] = om[k][l]
                            elif lm[i][j] == lm_ttx:
                                pm[i * 4 + k][j * 4 + l] = tty[k][l]
                            elif lm[i][j] == lm_tx:
                                pm[i * 4 + k][j * 4 + l] = ty[k][l]
                            elif lm[i][j] == lm_tz:
                                pm[i * 4 + k][j * 4 + l] = tz[k][l]
                            elif lm[i][j] == lm_ttz:
                                pm[i * 4 + k][j * 4 + l] = ttz[k][l]
        return pm
    
    

    def square_M_OBCZX(self, ky, n):
        return np.matmul(expm(-1j*self.get_matrix(ky, n, self.B, self.m2)*self.q2*self.T), (expm(-1j*self.get_matrix(ky, n, self.B, self.m1)*self.T)))

    def integrant_square_M(self, kx, ky, kz, E):
        s_0 = np.array([[complex(1, 0), complex(0, 0)],
                        [complex(0, 0), complex(1, 0)]])

        s_x = np.array([[complex(0, 0), complex(1, 0)],
                        [complex(1, 0), complex(0, 0)]])

        s_y = np.array([[complex(0, 0), complex(0, -1)],
                        [complex(0, 1), complex(0, 0)]])

        s_z = np.array([[complex(1, 0), complex(0, 0)],
                        [complex(0, 0), complex(-1, 0)]])
        tz_s0 = np.kron(s_z, s_0)
        tx_sx = np.kron(s_x, s_x)
        tx_sy = np.kron(s_x, s_y)
        tx_sz = np.kron(s_x, s_z)
        t0_s0 = np.kron(s_0, s_0)
        par_kx_H = -math.sin(kx)*tz_s0 + math.cos(kx)*tx_sx
        par_ky_H = -math.sin(ky)*tz_s0 + math.cos(ky)*tx_sy
        par_kz_H = -math.sin(kz)*tz_s0 + math.cos(kz)*tx_sz
        def U2(kx,ky,kz):
            return expm(-1j*self.H_0_M(kx, ky, kz, self.B, self.m2)*self.T)
        def U1(kx,ky,kz):
            return expm(-1j*self.H_0_M(kx, ky, kz, self.B, self.m1)*self.T)
        def U1U2(kx,ky,kz):
            return np.matmul(U2(kx,ky,kz), U1(kx,ky,kz))
        def inv_U(kx,ky,kz):
            return np.linalg.inv(U1U2(kx,ky,kz)-E*t0_s0)
        def par_kx_U(kx,ky,kz):
            h = 0.2
            return (1/(2*h))*(U1U2(kx+h,ky,kz)-U1U2(kx-h,ky,kz))
        def par_ky_U(kx,ky,kz):
            h = 0.2
            return (1/(2*h))*(U1U2(kx,ky+h,kz)-U1U2(kx,ky-h,kz))
        def par_kz_U(kx,ky,kz):
            h = 0.2
            return (1/(2*h))*(U1U2(kx,ky,kz+h)-U1U2(kx,ky,kz-h))
        def tr(A,B,C):
            return (np.matmul(A,np.matmul(B,C))).trace()
        def L(X,Y,T):
            return tr(X,Y,T)+tr(Y,T,X)+tr(T,X,Y)-tr(X,T,Y)-tr(Y,X,T)-tr(T,Y,X)
        Ax = np.matmul(inv_U(kx,ky,kz),par_kx_U(kx,ky,kz))
        Ay = np.matmul(inv_U(kx,ky,kz),par_ky_U(kx,ky,kz))
        Az = np.matmul(inv_U(kx,ky,kz),par_kz_U(kx,ky,kz))
        return L(Ax, Ay, Az)
    
    def integrant_square_M_kx(self,kx,E):
        s_0 = np.array([[complex(1, 0), complex(0, 0)],
                        [complex(0, 0), complex(1, 0)]])
        s_x = np.array([[complex(0, 0), complex(1, 0)],
                        [complex(1, 0), complex(0, 0)]])
        s_z = np.array([[complex(1, 0), complex(0, 0)],
                        [complex(0, 0), complex(-1, 0)]])
        tz_s0 = np.kron(s_z, s_0)
        tx_sx = np.kron(s_x, s_x)
        t0_s0 = np.kron(s_0, s_0)
        par_kx_H = -math.sin(kx)*tz_s0 + math.cos(kx)*tx_sx
        U2 = expm(-1j*self.H_0_M(kx, 0, 0, self.B, self.m2)*self.T)
        U1 = expm(-1j*self.H_0_M(kx, 0, 0, self.B, self.m1)*self.T)
        U_x = (-1j)*self.T*np.matmul(np.add(np.matmul(par_kx_H, U2),
                                            np.matmul(U2, par_kx_H)), U1)
        inv_U = (np.matmul(U2, U1)-E*t0_s0).conjugate()
        Q1 = np.matmul(inv_U, U_x)
        Tr_f = np.trace(Q1)
        return Tr_f
    
    def integral_static(self,kx):
        s_0 = np.array([[complex(1, 0), complex(0, 0)],
                        [complex(0, 0), complex(1, 0)]])
        s_x = np.array([[complex(0, 0), complex(1, 0)],
                        [complex(1, 0), complex(0, 0)]])
        s_z = np.array([[complex(1, 0), complex(0, 0)],
                        [complex(0, 0), complex(-1, 0)]])
        tz_s0 = np.kron(s_z, s_0)
        tx_sx = np.kron(s_x, s_x)
        t0_s0 = np.kron(s_0, s_0)
        par_kx_H = -math.sin(kx)*tz_s0 + math.cos(kx)*tx_sx
        H_inv = np.linalg.inv(self.H_0_M(kx,0,0,self.B, self.M))
        return np.trace(np.matmul(H_inv, par_kx_H))
    
    def w_1d(self,E):
        def fn_real(kx): return self.integrant_square_M_kx(
            kx, E).real
        def fn_imag(kx): return self.integrant_square_M_kx(
            kx, E).imag
        result_real, error_real = scipy.integrate.quad(lambda kx : fn_real(kx), -np.pi, np.pi)
        result_imag, error_imag = scipy.integrate.quad(lambda kx : fn_imag(kx), -np.pi, np.pi)
        return ((1j)/(2*np.pi))*(result_real + (1j)*result_imag)
    
    def w_3d(self, E):
        def fn_real(kz, ky, kx): return self.integrant_square_M(
            kx, ky, kz, E).real
        def fn_imag(kz, ky, kx): return self.integrant_square_M(
            kx, ky, kz, E).imag
        result_real, error_real = scipy.integrate.tplquad(fn_real, -np.pi, np.pi, lambda kx: -np.pi, lambda kx: np.pi,
                                                          lambda kx, ky: -np.pi, lambda kx, ky: np.pi)
        result_imag, error_imag = scipy.integrate.tplquad(fn_imag, -np.pi, np.pi, lambda kx: -np.pi, lambda kx: np.pi,
                                                          lambda kx, ky: -np.pi, lambda kx, ky: np.pi)
        return (-1/(24*(np.pi**2)))*(result_real + (1j)*result_imag)

    # def REQE_vs_k_obczx_square_M(self,ky_s,n):
    #         # kys = np.arange(-np.pi, np.pi + np.pi/ky_s, np.pi/ky_s)
    #         # band = []
    #         # IPR = []unitay_spectrum_pbc

    #         # for i in kys:
    #         #         print(i)
    #         #         w, v = LA.eig(self.square_M_OBCZX(i,n))
    #         #         band.append(w)
    #         #         V_Complex_Conjugate = np.conjugate(v)
    #         #         V_square = np.multiply(v,V_Complex_Conjugate)
    #         #         IPR_matrix = np.multiply(V_square,V_square)
    #         #         for k in range(4*n):
    #         #             a = np.sum(IPR_matrix[:,k])
    #         #             IPR.append(a)
    #         # band = np.array(band).flatten()
    #         # re_band = np.real(band)
    #         # im_band = np.imag(band)
    #         # QE_re_T = []
    #         # QE_im_T = []
    #         # for l in range(len(re_band)):
    #         #     re = -np.arctan(im_band[l]/re_band[l])
    #         #     im = 0.5*math.log(re_band[l]**2 + im_band[l]**2)
    #         #     QE_re_T.append(re)
    #         #     QE_im_T.append(im)
    #         # QE_re_T = np.array(QE_re_T)
    #         # QE_im_T = np.array(QE_im_T)
    #         # abs_E = []
    #         # for i in range(len(QE_re_T)):
    #         #     ab = math.sqrt(QE_re_T[i]**2 + QE_im_T[i]**2)
    #         #     abs_E.append(ab)
    #         # abs_E = np.array(abs_E)
    #         # cmap = LinearSegmentedColormap.from_list('mycmap', ['blue','red'])
    #         # plt.scatter(np.repeat(kys,4*n),QE_re_T, marker= '.', s=18, linewidths = 0.1, c=IPR, cmap=cmap)
    #         # cbar = plt.colorbar(orientation="vertical")
    #         # cbar.set_label(label="IPR", size=15)

    def Eig_mat(self, k1, k2,n):
        w = LA.eigvals(self.H_0_OBC_M(k1, k2, self.B, self.M, n))
        return np.abs(w)

    def reiman(self, n,kx_s,ky_s):
        kxs = np.arange(-0.5, 0 + np.pi/kx_s, np.pi/kx_s)
        kys = np.arange(0, 0.5 + np.pi/ky_s, np.pi/ky_s)
        Eigenvalue = np.zeros([len(kxs), len(kys)*4*n], dtype=complex)
        index = np.arange(1, len(kxs), 1)
        for i in range(len(kxs)):
            print(kxs[i])
            for j in range(4*n):
                print(j)
                A = self.Eig_mat(kxs[i], kys[i],n)
                Eigenvalue[i][4*n*i + j] = A[j]
            for m in index:
                print(m)
                if i < len(kxs) - m:
                    for j in range(4*n):
                        Eigenvalue[i][4*n * (i + m) +
                                      j] = self.Eig_mat(kxs[i], kys[i+m],n)[j]
                    for j in range(4*n):
                        Eigenvalue[(i + m)][4*n * i +
                                            j] = self.Eig_mat(kxs[i+m], kys[i],n)[j]
        
        z = np.repeat(Eigenvalue, 4*n, axis=0)
        return z
        # x = np.repeat(np.arange(-0.1235, -0.1200+ np.pi/kx_s, np.pi/kx_s), 4*n)
        # y = np.repeat(np.arange(0.1200, 0.1235 + np.pi/ky_s, np.pi/ky_s), 4*n)
        # # x1, y1 = np.meshgrid(x, y)
        # # fig = plt.figure()
        # # ax = fig.add_subplot(projection='3d')
        # # ax.scatter3D(x1, y1, z)
        # # plt.show()
        # cmap = LinearSegmentedColormap.from_list('mycmap', ['blue', 'red', 'green'])
        # fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
        # X,Y = np.meshgrid(x,y)
        # surf = ax.plot_surface(X, Y, z,
        #                linewidth=0, antialiased=False,alpha = 0.6)
        # ax.zaxis.set_major_locator(LinearLocator(10))
        # ax.zaxis.set_major_formatter('{x:.02f}')
        # plt.show()
        
        
    def cntrint(self):
        reE=np.arange(-1.5,1.5,0.2)
        imE=np.arange(-1.5,1.5,0.2)
        RE,IM=np.meshgrid(reE,imE)
        QT=np.zeros((len(reE),len(imE)))
        for i in range(len(reE)):
            print(i)
            for j in range(len(imE)):
                QT[i,j]=np.real(self.w_3d(reE[i]+1j*imE[j]))
        return QT
    
        
        

if __name__ == "__main__":
    d = 1
    l = 1
    M = 3
    B = np.array([0.2, 0.2, 0.2])
    a1 = np.pi/2
    q1 = 1
    q2 = 1
    T = 0.6
    o = 0.5
    m1 = 2.8
    m2 = 3.2
    m3 = 0.2
    m4 = 3.8