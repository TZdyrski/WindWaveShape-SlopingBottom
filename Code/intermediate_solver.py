#!/usr/bin/env python3
# intermediate_solver.py
import sys
import warnings
import scipy as sp
import numpy as np
import scipy.special as spec
from scipy.integrate import trapz, solve_ivp
import scipy.signal
from scipy.fftpack import diff as psdiff
from numpy import gradient
import xarray as xr
import data_csv
from inspect import signature
from useful_functions import round_sig_figs, derivative, depth, \
        depth_deriv, calculate_froude

class breaking_class():
    def __init__(self, breaking_froude=None, eps=None, mu=None,
            slope=None, P=None, x=None, dx=None,
            mirror_domain_boundary=None,
            shelf_break=None, slope_break_param=None,
            min_depth=None, deriv_type=None):

        self.breaking_froude = breaking_froude

        # Parameters
        self.eps = eps
        self.mu = mu
        self.slope = slope
        self.P = P

        # Depth kwargs
        self.x = x
        self.mirror_domain_boundary = mirror_domain_boundary
        self.shelf_break = shelf_break
        self.slope_break_param = slope_break_param
        self.min_depth = min_depth

        # Derivative kwargs
        self.dx = dx
        self.deriv_type = deriv_type

    def breaking_condition(self, y):
        froude_number = calculate_froude(y, self.x,
                **({'slope' : self.slope} if
                    self.slope is not None else {}),
                **({'mirror_domain_boundary' : self.mirror_domain_boundary} if
                    self.mirror_domain_boundary is not None else {}),
                **({'shelf_break' : self.shelf_break} if
                    self.shelf_break is not None else {}),
                **({'slope_break_param' : self.slope_break_param} if
                    self.slope_break_param is not None else {}),
                **({'min_depth' : self.min_depth} if
                    self.slope_break_param is not None else {}),
                dx = self.dx, deriv_type = self.deriv_type,
                eps=self.eps, mu=self.mu,
                **({'P' : self.P} if self.P is not None else {}),
                )

        # breaking_anywhere will be negative for non-breaking locations
        breaking_anywhere = froude_number - self.breaking_froude

        # Take the "most breaking" value
        breaking = np.max(breaking_anywhere)

        return breaking

    def breaking_condition_builtin(self, t, y):
        return self.breaking_condition(y)

    breaking_condition_builtin.terminal = True

class kdvSystem():

    def __init__(self, A=None, B=None, C=None, F=None, G=None, P=None,
            H=None, J=None, nu_bi=None, k_E_on_k_cutoff=None,
            filter_width_on_k_E=None, psiP=0, diffeq='KdVB', eps=0.2,
            mu=None, height=1, t_wind_start=0, t_ramp=0,
            slope=0, slope_break_param=None,
            shelf_break=0, min_depth=0.1,
            periodic=True, mirror_domain=True,
            breaking_froude=None,
            *args, **kwargs):
        """Initialize kdvSystem class instance.

        Solves a KdV-Burgers equation in the lab frame of the form
        A*\partial_t y + F*\partial_x y + B*y*\partial_x y +
          C*\partial_xxx y = G \partial_xx y - H \partial_xxxx y
        with y(x,t) the dependent function.
        Here, B/A determines the nonlinearity, C/A determines the
        dispersivity, F/A corresponds to a background counter-current,
        and G/A determines the damping rate.


        If F is not provided, choose value to give default, solitonic
        solution zero propagation velocity

        Parameters:
        A : float or None
            Sets the time scale of problem. Default is 1.
        B : float or None
            Sets the importance of the nonlinearity. Default is
            3/2*eps/sqrt(depth).
        C : float or None
            Sets the importance of the dispersivity. Default is
            1/6*mu*depth^(5/2).
        F : float or None
            Sets the background current strength. Default is sqrt(depth).
        G : float or None
            Sets the strength of the damping. If None, determine G from
            G=-1/2*P*eps*sqrt(depth), where P is the pressure forcing
            strength. Default is 0.
        H : float or None
            Sets the strength of the higher-order damping. Positive H is
            needed for stability when solving the KdV-Burgers equation
            with negative G. If None, determine H from H = nu_bi*eps.
            Default is 0.
        J : float or None
            Sets the strength of the sloping bottom term. Default is
            1/4*(derivative of depth)/depth.
        P : float or None
            Sets the strength of the pressure forcing. Default is 0.
        nu_bi : float or None
            Sets the strength of the biviscosity. Default is 0.
        k_E_on_k_cutoff : float or None
            Sets the location of the wavenumber cutoff in (spatial)
            frequency space. If zero, do not filter in frequency space.
            Default is 0.
        filter_width_on_k_E : float or None
            Determines the width of the tanh wavenumber cutoff function
            in (spatial) frequency space. Default is 1.
        psiP : float or None
            The wind phase, or the shift of the pressure relative to the
            surface height p(x,t) = eta(x+psiP,t). This is used for
            Generalized Miles-type forcings. Default is 0.
        height : float or None
            Height of initial condition used when y0='kdv'. Default is 1.
        diffeq : 'KdVB' or 'KdVNL'
            Specifies for which equation we are generating the sparcity
            matrix. 'KdVB' is KdV-Burgers, while 'KdVNL' is nonlocal
            KdV. Default is'KdVB'.
        t_wind_start : float or None
            Time at which the forcing G begins ramping up. Default is 0.
        t_ramp : float or None
            Time for forcing G to ramp up. Default is 0.
        slope : float
            The (physical) slope of the beach, defined as the rise/run
            when both are measured in the same units. Note: this will
            likely not be the same as the slope of the nondimensional
            coordinates, which is (nondim rise)/(nondim run) = (physical
            slope)*(run units)/(rise units). Default is 0.
        slope_break_param: int or None
            The parameter determining the sharpness of the transition
            from flat-bottom to sloping bottom. Default is None.
        shelf_break : Float
            The location where the shelf begins to slope upwards.
            Default is 0.
        min_depth : Float
            The minimum depth at which the shelf levels off to a flat
            plateau. Default is 0.1.
        periodic : boolean
            If True, omit last point to enable periodic wrapping.
            Also, use periodic derivatives and boundary conditions.
            Default is True.
        mirror_domain : boolean
            If True, mirror functional coefficients A, B, C, etc.
            Implies periodic=True. Default is False.
        breaking_froude : Float or None
            The froude number at which breaking is assumed to occur and
            the simulation should stop. If None, don't check the froude
            number for determining when to stop the simulation. Default
            is None.
        """

        ## Physical parameters

        # sqrt(C/B) = width
        # A/B*sqrt(C/B) width/speed=travel time
        # A/G*C/B = decay time
        # G/sqrt(B*C) = travel time/decay time

        self.eps = eps
        self.height = height

        if mu is not None:
            self.mu = mu
        else:
            self.mu = 3/4*height*eps

        self.psiP = psiP
        self.diffeq = diffeq

        if A is not None:
            self.A = A
        else:
            self.A = 1

        if B is not None:
            self.B = B
        else:
            self.B = 3/2*self.eps

        if C is not None:
            self.C = C
        else:
            self.C = 1/6*self.mu

        if F is not None:
            self.F = F
        else:
            self.F = 1

        if G is not None and P is not None:
            raise ValueError('Cannot provide both G and P to kdvSystem constructor.')
        elif P is not None:
            self.G = -1/2*P*self.eps
        elif G is not None:
            self.G = G
            P = -2*self.G/self.eps
        else:
            self.G = 0

        if H is not None and nu_bi is not None:
            raise ValueError('Cannot provide both H and nu_bi to kdvSystem constructor.')
        elif nu_bi is not None:
            self.H = nu_bi*self.eps
        elif H is not None:
            self.H = H
        else:
            self.H = 0

        if J is not None:
            self.J = J
        else:
            self.J = 0

        if k_E_on_k_cutoff is not None:
            self.k_E_on_k_cutoff = k_E_on_k_cutoff
        else:
            self.k_E_on_k_cutoff = 0

        if filter_width_on_k_E is not None:
            self.filter_width_on_k_E = filter_width_on_k_E
        else:
            self.filter_width_on_k_E = 1

        if self.diffeq == 'KdVNL' and P<0:
            # For nonlocal KdV (Generalized Miles), we always use P>0.
            # Since we previously used P<0 to denote wind blowing in the
            # opposite direction, simply change the sign of P (and G),
            # while flipping the sign of psiP (which *correctly* flips
            # the wind direction for KdVNL)
            self.P = -self.P
            self.G = -self.G
            self.psiP = -self.psiP

        # Make coefficients into functions
        self.A = self.functionalize(self.A)
        self.B = self.functionalize(self.B)
        self.C = self.functionalize(self.C)
        self.G = self.functionalize(self.G)
        self.F = self.functionalize(self.F)
        self.H = self.functionalize(self.H)
        self.J = self.functionalize(self.J)

        if t_wind_start is not None:
            self.t_wind_start = t_wind_start
        else:
            self.t_wind_start = 0

        if t_ramp is not None:
            self.t_ramp = t_ramp
        else:
            self.t_ramp = 0

        # Add depth dependence
        self.mirror_domain = mirror_domain
        if self.mirror_domain:
            self.periodic = True
        else:
            self.periodic = periodic

        if shelf_break is not None:
            self.shelf_break = shelf_break
        else:
            self.shelf_break = 0

        # Note that self.mirror_domain_boundary is defined
        # later, in set_spatial_grid, once we know the original,
        # non-doubled domain length

        speed = lambda x : np.sqrt(depth(x, slope=slope, mu=self.mu,
            mirror_domain_boundary=self.mirror_domain_boundary,
            shelf_break=self.shelf_break,
            **({'slope_break_param' : slope_break_param} if
                slope_break_param is not None else {}),
            **({'min_depth' : min_depth} if
                min_depth is not None else {}),
            ))

        B_prior = self.B
        self.B = lambda x,t : B_prior(x,t)\
                /np.sqrt(depth(x, slope=slope, mu=self.mu,
                        mirror_domain_boundary=self.mirror_domain_boundary,
                        shelf_break=self.shelf_break,
                        **({'slope_break_param' : slope_break_param} if
                            slope_break_param is not None else {}),
                        **({'min_depth' : min_depth} if
                            min_depth is not None else {}),
                        ))
        C_prior = self.C
        self.C = lambda x,t : C_prior(x,t)\
                *depth(x, slope=slope, mu=self.mu,
                        mirror_domain_boundary=self.mirror_domain_boundary,
                        shelf_break=self.shelf_break,
                        **({'slope_break_param' : slope_break_param} if
                            slope_break_param is not None else {}),
                        **({'min_depth' : min_depth} if
                            min_depth is not None else {}),
                        )**(5/2)
        F_prior = self.F
        self.F = lambda x,t : F_prior(x,t)*speed(x)
        G_prior = self.G
        self.G = lambda x,t : G_prior(x,t)\
                *np.sqrt(depth(x, slope=slope, mu=self.mu,
                        mirror_domain_boundary=self.mirror_domain_boundary,
                        shelf_break=self.shelf_break,
                        **({'slope_break_param' : slope_break_param} if
                            slope_break_param is not None else {}),
                        **({'min_depth' : min_depth} if
                            min_depth is not None else {}),
                        ))
        # Note: add depth dependence for J, rather than multiply it,
        # since the flat bottom case gives J_prior=0
        J_prior = self.J
        self.J = lambda x,t : J_prior(x,t)\
                +1/4*depth_deriv(x, slope=slope, mu=self.mu,
                        mirror_domain_boundary=self.mirror_domain_boundary,
                        shelf_break=self.shelf_break,
                        **({'slope_break_param' : slope_break_param} if
                            slope_break_param is not None else {}),
                        **({'min_depth' : min_depth} if
                            min_depth is not None else {}),
                        )/\
                np.sqrt(depth(x, slope=slope, mu=self.mu,
                        mirror_domain_boundary=self.mirror_domain_boundary,
                        shelf_break=self.shelf_break,
                        **({'slope_break_param' : slope_break_param} if
                            slope_break_param is not None else {}),
                        **({'min_depth' : min_depth} if
                            min_depth is not None else {}),
                        ))

        if breaking_froude is not None:
            self.breaking_froude = breaking_froude
            self.breaking = breaking_class(
                    slope=slope,
                    shelf_break=self.shelf_break,
                    **({'slope_break_param' : slope_break_param} if
                        slope_break_param is not None else {}),
                    **({'min_depth' : min_depth} if
                        min_depth is not None else {}),
                    breaking_froude=breaking_froude,
                    eps=self.eps, mu=self.mu, P=P,
                    )
        else:
            self.breaking = None

    @staticmethod
    def functionalize(obj):
        if not callable(obj):
            temp = obj
            obj = lambda x, t : temp
        return obj

    def _calculate_m(self):
        # If height and wave_length are specified, then m is fixed
        # from wave_length = 2*K(m)*sqrt(12*C/B*m/height)
        if self.wave_length == np.inf:
            m = 1
        else:
            from scipy.optimize import fsolve
            m = fsolve(lambda m : self.wave_length -
                    2*spec.ellipk(m)*np.sqrt(12*
                        self.C(-np.inf,0)/self.B(-np.inf,0)*m/self.height),0.9999999)

        # Round to num_sig_figs significant figures (to prevent
        # machine precision causing, eg, m = 1.0000000000000002 to
        # throw an error)
        # Source:
        # https://stackoverflow.com/questions/3410976/
        num_sig_figs = 5
        m_rounded = round_sig_figs(m, num_sig_figs)
        if m_rounded > 1 or m_rounded < 0:
            raise(ValueError("m = 2*B/3/C must be at least 0"+
                " and less than 1; m was calculated to be "+
                str(m_rounded)))

        if m_rounded == 1:
            # Due to machine precision, it is possible that m is
            # slightly larger than 1 (though not too much larger, since
            # we have already checked m=1 to num_sig_figs significant
            # figures). It is also possible that, due to machine
            # precision, m is slightly less than 1 when it should be
            # identically 1. Though this is less of an issue (any value
            # of m in [0,1] is allowed), we have specific routines in
            # place for m == 1 identically to deal with K(m) = infinity.
            # Therefore, it is beneficial to ensure that all m
            # approximately equal to 1 are rounded to 1 identically. In
            # either case, set m to 1 identically.
            m = 1

        return m

    def _cnoidal_wavelength(self):
        """Return the wavelength of a cnoidal wave."""
        K = spec.ellipk(self.m)

        wave_length = 4*K

        return wave_length

    def set_spatial_grid(self, max_xLen=None, xNum=None,
            xStep=0.025, xOffset=None,
            wave_length=2*np.pi, NumWaves=1, spectral=False,
            deriv_type=None, *args,
            **kwargs):
        """Set the x coordinate grid.

        Parameters
        ----------
        max_xLen : float or None
            The maximum length of the x domain. The domain size is
            calculated as min(NumWaves*wave_length, max_xLen). Default is
            None.
        xNum : float or None
            Number of grid points in x domain. If None, xStep
            must be specified. Default is None.
        xStep : float or None
            Spacing between grid points in x domain. If
            None, xNum must be specified. Default is 0.05.
        xOffset : float, 'nice_value', or None
            Distance that origin is offset from the center of the
            domain. 'nice_value' gives a nice shift slightly to the
            right a distance of 8*np.sqrt(abs(self.C)/abs(self.B)).
            Default is 0.
        wave_length : float or None
            Wave length. Default is 2*np.pi.
        NumWaves : float or None
            Number of (periodic) wavelengths to include in domain. Default is
            1.
        deriv_type : 'periodic_fd', 'FFT', 'gradient', or None
            Which type of derivative to utilize. If None, then choose
            periodic_fd if self.periodic == True, else 'gradient'.
            Default is None.

        Returns
        -------
        None
        """

        self.NumWaves = NumWaves

        if deriv_type is None:
            if self.periodic:
                self.deriv_type = 'periodic_fd'
            else:
                self.deriv_type = 'gradient'
        else:
            self.deriv_type = deriv_type

        # Offset origin from display window
        if xOffset == 'nice_value':
            self.xOffset = 8*np.sqrt(abs(self.C(-np.inf,0))/abs(self.B(-np.inf,0)))
        elif xOffset is not None:
            self.xOffset = xOffset
        else:
            self.xOffset = 0

        self.wave_length = wave_length
        # Use generator expressions encase max_xLen is None
        self.xLen = min((x for x in [self.NumWaves*self.wave_length,
            max_xLen] if x is not None))

        self.mirror_domain_boundary = None
        if self.mirror_domain:
            self.mirror_domain_boundary = self.xLen/2-self.xOffset
            # Double xLen if the domain should be mirrored
            self.xOffset = self.xOffset - self.xLen/2
            self.xLen = 2*self.xLen

            if self.breaking is not None:
                self.breaking.mirror_domain_boundary = \
                        self.mirror_domain_boundary

        if (xNum is None and xStep is None) or \
                (xNum is not None and xStep is not None):
                    raise(ValueError('Exactly one of xNum or xStep must be specified'))

        if xNum is not None:
            self.xNum = xNum
        else:
            # xNum = xLen/xStep = NumWaves*wave_length/xStep, but to
            # prevent rounding errors; round wave_length/xStep, then
            # multiply by NumWaves
            if self.periodic:
                self.xNum = int(round(self.xLen/xStep))
            else:
                self.xNum = int(round(self.xLen/xStep))+1

        if self.periodic:
            # Usually it would be dx=xLen/(xNum-1), but since we have
            # periodic boundary conditions, we don't need the -1
            self.dx = self.xLen / self.xNum
        else:
            self.dx = self.xLen / (self.xNum -1)

        self.x = np.linspace(
                -0.5*self.xLen-self.xOffset,
                0.5*self.xLen-self.xOffset,
                self.xNum,
                endpoint=(not self.periodic)
                )

        self.spectral = False
        if spectral:
            self.spectral = True

            from dedalus import public as de
            from fractions import Fraction

            # De-alias by 3/2 for quadratic nonlinearity
            dealias_factor=Fraction(3,2)

            if self.periodic:
                # Add dx to right endpoint since we specify [xmin,xmax) for
                # periodic BCs, but Dedalus wants closed intervals
                # [xmin,xmax+dx]
                endpoints = (self.x[0], self.x[-1]+self.dx)
            else:
                endpoints = (self.x[0], self.x[-1])

            # Ensure that the number of de-aliased points
            # xNum*dealias_factor is a whole number
            denom = dealias_factor.denominator
            self.xNum = int(np.ceil(self.xNum/denom)*denom)

            # Create basis and domain
            if self.periodic:
                x_basis = de.Fourier('x', self.xNum, interval=endpoints,
                        dealias=dealias_factor)
            else:
                x_basis = de.Chebyshev('x', self.xNum, interval=endpoints,
                        dealias=dealias_factor)
            self.domain = de.Domain([x_basis], np.float64)

            self.x = self.domain.grid(0)
            # Depending on the basis, it is likely that dx is no longer
            # constant
            self.dx = np.diff(self.x)

            # Print details of domain
            print('Number of Coefficients: '+str(self.domain.all_elements()[0].size))
            print('Grid spacing (avg): '+str(np.mean(self.domain.all_grid_spacings()[0])))
            print('Grid spacing (min): '+str(np.amin(self.domain.all_grid_spacings()[0])))
            print('Grid spacing (max): '+str(np.amax(self.domain.all_grid_spacings()[0])))

        if self.breaking is not None:
            # Insert the x-coordinate into breaking_condition
            self.breaking.x = self.x
            self.breaking.dx = self.dx
            self.breaking.deriv_type = self.deriv_type

    def set_temporal_grid(self, tLen=3, tNum='density', spectral=False,
            *args, **kwargs):
        """Set the t-coordinate grid.

        Parameters
        ----------
        tLen : float or None
            Length of t domain. Default is 3.
        tNum : float, 'density', or None
            Number of grid points in t domain. 'density' chooses tNum so
            that the temporal density (tLen/tNum) is equal to the
            spatial density (xLen/xNum) to the 4th power. Default is
            'density'.

        Returns
        -------
        None
        """

        self.tLen = tLen

        if tNum == 'density' and not spectral:
            self.tNum = int(1/240*self.tLen/(self.xLen/self.xNum)**4)
        elif tNum == 'density' and spectral and not self.periodic:
            self.tNum = int(10*self.tLen/(self.xLen/self.xNum))
        elif tNum == 'density' and spectral and self.periodic:
            self.tNum = int(3/8*self.tLen/(self.xLen/self.xNum))
        else:
            self.tNum = tNum

        self.t, self.dt = np.linspace(0, self.tLen, self.tNum, retstep=True)

    def set_initial_conditions(self, y0='kdv', initial_peak=0,
            solitary_order=1, *args, **kwargs):
        """Set the initial conditions.
        Parameters
        ----------
        y0 : array_like or 'kdv'
            Given initial condition. If array_like, must have same size as
            self.x array. 'kdv' gives a cnoidal wave profile which
            satisfies the unforced KdV equation. Default is a 'kdv'.

        Returns
        -------
        None
        """

        self.initial_peak = initial_peak

        if type(y0) == np.ndarray:
            self.y0 = y0
            if self.spectral:
                raise(ValueError('Cannot provide y0 initial condition'+\
                        ' as matrix after passing spectral=True to'+\
                        ' set_spatial_grid'))
        elif y0 == 'kdv':
            # Ensure that the previously set height has the correct sign
            if np.sign(self.height) != np.sign(self.B(-np.inf,0)*self.C(-np.inf,0)):
                raise(ValueError("sgn(H) must equal sgn(B*C)"))

            # Calculate m
            self.m = self._calculate_m()
            m = self.m

            if m == 1:
                k0 = np.sqrt(self.height*self.B(-np.inf,0)/self.C(-np.inf,0)/12)
                if solitary_order == 1:
                    waveNum = k0
                elif solitary_order == 2:
                    waveNum = k0*(1-5/8*self.height*self.eps)
                elif solitary_order == 3:
                    waveNum = k0*(1-5/8*self.height*self.eps+\
                            71/128*self.height**2*self.eps**2)
                else:
                    raise(ValueError('solitary_order must be 1, 2, or '\
                            '3, but '+str(solitary_order)+' was given'))

                if self.periodic:
                    S_unshifted = 1/np.cosh(waveNum*(self.x))
                    S = np.roll(S_unshifted,
                            shift=int(round(self.initial_peak/self.dx)))
                else:
                    S = 1/np.cosh(waveNum*(self.x-self.initial_peak))
                if solitary_order == 1:
                    self.y0 = self.height*S**2
                elif solitary_order == 2:
                    self.y0 = self.height*(S**2 - 3/4*self.height*self.eps*(S**2-S**4))
                elif solitary_order == 3:
                    self.y0 = self.height*(S**2 - 3/4*self.height*self.eps*(S**2-S**4)
                            + self.height**2*self.eps**2*(5/8*S**2 -
                                151/80*S**4 + 101/80*S**6))
                else:
                    raise(ValueError('solitary_order must be 1, 2, or '\
                            '3, but '+str(solitary_order)+' was given'))

            else:
                K = spec.ellipk(m)
                E = spec.ellipe(m)

                cn = spec.ellipj((self.x-self.initial_peak)/self.wave_length*2*K,m)[1]
                trough = self.height/m*(1-m-E/K)
                self.y0 = trough + self.height*cn**2

        else:
            raise(ValueError("y0 must be array_like or 'kdv'"))

    def add_sponge_layer(self, sponge_strength=0, sponge_absorb_width=5,
            sponge_ramp_width=1, **kwags):
        """
        Adds a tanh sponge layer to the edges of the domain by
        adding a damping term to self.J, which is linear damping term
        -self.J*y.

        sponge_strength : float
            The coefficient of the absorbing sponge boundary layer in
            the J*u term. Default is 0.
        sponge_absorb_width : float
            The width of the sponge bounder layer absorbing region.
            Default is 5.
        sponge_ramp_width : float
            The width of the sponge bounder layer transition region.
            Default is 1.
        """

        xLeft = self.x[0]
        # Calculate xRight using xLen, rather than self.x[-1], to ensure
        # that half-open, periodic intervals [a,b) use xRight=b
        xRight = self.xLen + xLeft

        # Define absorbing boundary layers at left and right sides
        sponge = lambda x : sponge_strength*(
                np.tanh((x-xRight+sponge_absorb_width)/sponge_ramp_width)
                +np.tanh(-(x-xLeft-sponge_absorb_width)/sponge_ramp_width)
                )

        J_prior = self.J
        self.J = lambda x,t : J_prior(x,t) + sponge(x)

    def boost_frame(self, boostVelocity=0, **kwargs):
        """ Boost frame to boostVelocity.

        Boost the frame to boostVelocity by adjusting the F coefficient
        (corresponding to a Galilean boost or the introduction of a
        background current).

        Parameters
        ----------
        boostVelocity : float or 'kdv'
            The type of wave. If 'cnoidal', a value is chosen to cancel
            the propagation of the solution to the unforced KdV
            equation with zero damping.
        """

        if boostVelocity == 'kdv':
            # Choose value to give default, KdV solution zero
            # propagation velocity
            m = self.m
            K = spec.ellipk(m)
            E = spec.ellipe(m)

            self.F = -2/3*self.B(-np.inf,0)*self.height/m*(1-1/2*m-3/2*E/K)
        else:
            self.F = -boostVelocity*self.A(-np.inf,0)

        # Make coefficients into functions
        self.F = self.functionalize(self.F)

    def ramp_wind(self):
        # Start wind just as the wave hits the slope, and ramp up over
        # one "body-crossing time" ("wave width"/c0)

        # Half-width is L_0 (from Knowles definition)
        # Nondim half-width is L_0' = L_0/L_0 = 1
        # (Primes denote the nondim variables used throughout this solver)
        half_width = 1

        m = self.m
        K = spec.ellipk(m)
        E = spec.ellipe(m)

        c0 =  self.F(-np.inf,0)/self.A(-np.inf,0) \
            +2/3*(self.B(-np.inf,0)/self.eps)/self.A(-np.inf,0)\
            *self.height*self.eps/m*(1-1/2*m-3/2*E/K)

        start = self.initial_peak
        stop = self.shelf_break - half_width

        t_wind_start = (stop-start)/c0
        t_wind_start = max(t_wind_start, 0)

        self.t_wind_start = t_wind_start

        # Ramp up over one "body-crossing time"
        self.t_ramp = (2*half_width)/c0

    def set_x_window(self, xMin=None, xMax=None, xScale=1, *args, **kwargs):
        """Set x_window, the portion of the x domain to plot.

        Parameters
        ----------
        xMin : float, 'nice_value', or None
            Minimum x coordinate of x_window. 'nice_value" gives a nice
            window of -17.5*np.sqrt(abs(C)/abs(B))-xOffset. Default is
            -xLen/2-xOffset.
        xMax : float, 'nice_value' or None
            Maximum x coordinate of x_window. 'nice_value' gives a nice
            window of 20*np.sqrt(abs(C)/abs(B))-xOffset. Default is
            xLen/2-xOffset.
        xScale : float
            Amount to scale xMin and xMax by. Default is 1.

        Returns
        -------
        None
        """

        if xMin == 'nice_value':
            self.xMin = -17.5*np.sqrt(abs(self.C(-np.inf,0))/
                    abs(self.B(-np.inf,0)))-self.xOffset
        elif xMin is not None:
            self.xMin = xMin
        else:
            self.xMin = -self.xLen/2-self.xOffset

        if xMax == 'nice_value':
            self.xMax = 20*np.sqrt(abs(self.C(-np.inf,0))/
                    abs(self.B(-np.inf,0)))-self.xOffset
        elif xMax is not None:
            self.xMax = xMax
        else:
            self.xMax = self.xLen/2-self.xOffset


        self.xWin = [self.xMin*xScale, self.xMax*xScale]

    def get_masked_x(self):
        """Get the x coordinate vector with coordinates outside x_window
        masked.

        Returns
        -------
        xMasked : numpy.ma.core.MaskedArray
            The x domain with regions outside x_window masked.
        """

        # Set x limits
        xMasked = np.ma.masked_outside(self.x,*self.xWin)
        return xMasked

    def set_snapshot_ts(self, snapshot_fracs='xNum', snapshot_ts=None, *args,
            **kwargs):
        """Set the snapshot times.

        Set the snapshot times as a fraction of the total time domain
        length. Any snapshot times after the last time step are set to
        the last time step. Any snapshot times before the first time
        step are set to the first time step.

        Parameters
        ----------
        snapshot_fracs : array_like, 'xNum', 'all', or None
            Times, as a fraction of the total time domain length, at
            which to display snapshots. If 'all', all calculated times
            are displayed. If 'xNum', return every xNum points (so that
            the returned t-grid is the same size as the returned
            x-grid). Exactly one of snapshot_fracs and snapshot_ts must
            be None. Default is None.
        snapshot_ts : array_like or None
            Times at which to display snapshots. At most one of
            snapshot_fracs and snapshot_ts can be not None. Default is
            None.

        Returns
        -------
        None
        """

        if (snapshot_fracs is None and snapshot_ts is None) or \
                (snapshot_fracs is not None and snapshot_ts is not None):
                    raise(ValueError('Exactly one of snapshot_fracs or snapshot_ts must be specified'))

        if snapshot_fracs == 'xNum':
            # Choose indices so that we return xNum timesteps (or tNum,
            # whichever is smaller)
            snapshot_indxs = np.arange(start=0, stop=self.tNum,
                    step=max(1,int(self.tNum/self.xNum)))
            # Ensure we also capture the last timestep
            if self.tNum-1 not in snapshot_indxs:
                snapshot_indxs = np.append(snapshot_indxs, self.tNum-1)
            snapshot_ts = np.array(self.t)[snapshot_indxs]

        elif snapshot_fracs == 'all':
            snapshot_ts = self.t
            snapshot_indxs = np.arange(0,self.tNum)

        else:
            # Either snapshot_ts is already provided, or snapshot_fracs
            # is array_like
            if snapshot_fracs is not None:
                # Convert snapshot fractions to snapshot times
                snapshot_ts = np.array(snapshot_fracs)*self.tLen

            # Convert snapshot times to snapshot indexes
            snapshot_indxs = np.floor(snapshot_ts*self.tNum/self.tLen).astype(int)

            # Ensure that indexes do not underflow
            ts_too_big_indxs = snapshot_indxs < 0
            snapshot_indxs[ts_too_big_indxs] = 0

            # Ensure that indexes do not overflow
            ts_too_big_indxs = snapshot_indxs >= self.t.size
            snapshot_indxs[ts_too_big_indxs] = self.t.size-1

            # Get actual snapshot times
            snapshot_ts = self.t[snapshot_indxs]

        self.snapshot_indxs = snapshot_indxs
        self.snapshot_ts = snapshot_ts

    def _kdvb(self, t, u, x=0, terms=False, *args, **kwargs):
        """Differential equation for the KdV-Burgers equation."""
        ux = derivative(u, dx=self.dx, order=1, **kwargs)
        uxx = derivative(u, dx=self.dx, order=2, **kwargs)
        uxxx = derivative(u, dx=self.dx, order=3, **kwargs)
        uxxxx = derivative(u, dx=self.dx, order=4, **kwargs)

        # Ramp the forcing
        if np.isclose(self.t_ramp,0):
            ramp = np.heaviside(t-self.t_wind_start,1)
        else:
            ramp = np.minimum(1,(t-self.t_wind_start)/self.t_ramp)\
                    *np.heaviside(t-self.t_wind_start,1)

        # Compute du/dt
        dudt = -u*ux*self.B(x,t)/self.A(x,t) \
                -uxxx*self.C(x,t)/self.A(x,t) \
                -ux*self.F(x,t)/self.A(x,t) \
                +uxx*self.G(x,t)*ramp/self.A(x,t) \
                -uxxxx*self.H(x,t)/self.A(x,t) \
                -u*self.J(x,t)/self.A(x,t)


        # Return the contributions of the individual terms
        if terms:
            return dudt, {'Change':dudt,
                    'Advection':self.B(x,t)/self.A(x,t)*u*ux,
                    'Dispersion':self.C(x,t)/self.A(x,t)*uxxx,
                    'Current':self.F(x,t)/self.A(x,t)*ux,
                    'Shoaling':self.J(x,t)/self.A(x,t)*u,
                    'Wind':-self.G(x,t)*ramp/self.A(x,t)*uxx,
                    'Hyperviscosity':self.H(x,t)/self.A(x,t)*uxxxx}
        else:
            return dudt

    def _kdvnl(self, t, u, x=0, terms=True, *args,
            **kwargs):
        """Differential equation for the nonlocal-KdV equation."""

        ux = derivative(u, dx=self.dx, order=1, **kwargs)
        uxxx = derivative(u, dx=self.dx, order=3, **kwargs)
        uxxxx = derivative(u, dx=self.dx, order=4, **kwargs)
        uxnl = np.roll(ux,
                shift=int(round(-self.psiP*self.wave_length/(2*np.pi)/self.dx)),
                axis=0)

        # Ramp the forcing
        if np.isclose(self.t_ramp,0):
            ramp = np.heaviside(t-self.t_wind_start,1)
        else:
            ramp = np.minimum(1,(t-self.t_wind_start)/self.t_ramp)\
                    *np.heaviside(t-self.t_wind_start,1)

        # Compute du/dt
        dudt = -u*ux*self.B(x,t)/self.A(x,t) \
                -uxxx*self.C(x,t)/self.A(x,t) \
                -ux*self.F(x,t)/self.A(x,t) \
                +uxnl*self.G(x,t)*ramp/self.A(x,t) \
                -uxxxx*self.H(x,t)/self.A(x,t) \
                -u*self.J(x,t)/self.A(x,t)

        # Return the contributions of the individual terms
        if terms:
            return dudt, {'Change':dudt,
                    'Advection':self.B(x,t)/self.A(x,t)*u*ux,
                    'Dispersion':self.C(x,t)/self.A(x,t)*uxxx,
                    'Current':self.F(x,t)/self.A(x,t)*ux,
                    'Shoaling':self.J(x,t)/self.A(x,t)*u,
                    'Wind':-self.G(x,t)*ramp/self.A(x,t)*uxx,
                    'Hyperviscosity':self.H(x,t)/self.A(x,t)*uxxxx}
        else:
            return dudt

    def _JacSparcity(self, *args, **kwargs):
        """Return the Jacobian sparcity matrix.

        Returns
        -------
        jacSparcity : numpy.ndarray
            An array with zeros representing where the Jacobian should
            not have entries, and ones where it may.
        """

        def _fill_banded(a, val, width=1):
            """
            Fill an array with a banded value.

            Source: https://stackoverflow.com/questions/16131972/extract-and-set-thick-diagonal-of-numpy-array

            Parameters
            ----------
            a : numpy.ndarray
                Array to fill.
            val : float
                Value to fill band with.
            width : integer or None
                Number of diagonals to fill. 1 corresponds to main diagonal,
                2 corresponds to main diagonal as well as one superdiagonal
                and 1 subdiagonal, etc. Default is 1.

            Returns
            -------
            a : numpy.ndarray
                Array with filled-in band of values.
            """
            mask = np.abs(np.add.outer(np.arange(a.shape[0]),
                -np.arange(a.shape[1]))) < width
            a[mask] = val
            return a

        # Since we only have 3rd derivatives, create a banded sparcity matrix
        # with ones on the three upper/lower off-diagonals
        zeroArray = np.zeros((self.x.size,self.x.size))
        jacSparcity = _fill_banded(zeroArray,1,4)
        if self.diffeq == 'KdVNL':
            shift = np.roll(np.identity(self.x.size),
                    shift=int(round(-self.psiP*self.wave_length/(2*np.pi)/self.dx)), axis=0)
            jacSparcity = np.logical_or(jacSparcity,shift)

        return jacSparcity

    def solve_system_builtin(self, tStep_stats=False, *args, **kwargs):
        """Use builtin methods to solve the differential
        equation on a periodic domain. If self.diffeq == 'KdVB', solve
        the KdV-Burgers equation; if self.diffeq == 'KdVNL', solve the
        nonlocal KdV equation."""

        import scipy_ivp_dt
        sp.integrate.solve_ivp = scipy_ivp_dt.solve_ivp

        if self.diffeq == 'KdVB':
            # KdV-Burgers
            eqn = self._kdvb
        elif self.diffeq == 'KdVNL':
            # Nonlocal KdV
            eqn = self._kdvnl

        sol = sp.integrate.solve_ivp(
                lambda t,u: eqn(t,u,self.x,deriv_type=self.deriv_type),
                (0,self.tLen),
                self.y0,
                t_eval=self.snapshot_ts,
                method='RK23',
                **({'events' :
                    self.breaking.breaking_condition_builtin} if
                    self.breaking is not None else {}),
                )

        if sol['t'].size < self.t.size:
            # The solver stopped early
            # Truncate times
            self.snapshot_ts = sol['t']
            self.tLen = self.snapshot_ts[-1] - self.t[0]
            self.t = self.t[self.t <= self.tLen]
            self.tNum = self.t.size

        if tStep_stats:
            # Calculate time steps used
            tStep = np.diff(sol.t_solver)
            self.tStep_min = np.min(tStep)
            self.tStep_max = np.max(tStep)
            self.tStep_mean = np.mean(tStep)

        self.sol = sol['y']
        # Save the contributions of the individual terms
        self.PDEterms = eqn(self.snapshot_ts, self.sol,
                deriv_type=self.deriv_type, terms=True)[1]
        for key in self.PDEterms:
            self.PDEterms[key] = self.PDEterms[key].T

    def solve_system_ab3(self, max_height=np.inf, max_slope=np.inf,
            tStep_stats=False, *args, **kwargs):
        """Use 3rd-order Adams-Bashforth method to solve the
        differential equation. If self.diffeq ==
        'KdVB', solve the KdV-Burgers equation; if self.diffeq ==
        'KdVNL', solve the nonlocal KdV equation."""

        dt = self.dt

        nx = self.x.size
        nt = self.t.size
        nt_snapshots = self.snapshot_indxs

        y = np.empty((nt_snapshots.size,nx), dtype=np.float64)
        y[0,:] = self.y0

        if self.diffeq == 'KdVB':
            rhs_eqn = self._kdvb
        elif self.diffeq == 'KdVNL':
            rhs_eqn = self._kdvnl

        # Save the contributions of the individual terms
        PDEterms = {k: np.empty((nt_snapshots.size,nx),
            dtype=np.float64) for k in ['Change', 'Advection',
            'Dispersion', 'Current', 'Shoaling', 'Wind', 'Hyperviscosity']}
        terms = rhs_eqn(0, y[0,:], x=self.x, deriv_type=self.deriv_type,
                terms=True)[1]
        for key in terms:
            PDEterms[key][0,:] = terms[key]

        yn = y[0,:]
        for n in range(0,nt-1):
            if n == 0:
                # First step is an Euler step
                RHS0, terms = rhs_eqn(n*dt, y[n,:], x=self.x,
                        deriv_type=self.deriv_type, terms=True)
                # Calculate next step
                yn = yn + dt*RHS0

                RHS1 = RHS0

            elif n == 1:
                # Second step is a 2nd order Adams-Bashforth step
                RHS0, terms = rhs_eqn(n*dt, y[n,:], x=self.x,
                        deriv_type=self.deriv_type, terms=True)
                # Calculate next step
                yn = yn + dt*(3/2*RHS0 - 1/2*RHS1)

                RHS2 = RHS1
                RHS1 = RHS0
            else:
                # Later steps are all 3rd order Adams-Bashforth steps
                RHS0, terms = rhs_eqn(n*dt, yn, x=self.x,
                        deriv_type=self.deriv_type, terms=True)
                # Calculate next step
                yn = yn + dt*(23/12*RHS0 - 16/12*RHS1 + 5/12*RHS2)

                RHS2 = RHS1
                RHS1 = RHS0

            # Check if maximum slope is less than max_slope
            if max_slope != np.inf:
                maxSlope = np.max(np.abs(
                    derivative(yn, dx=self.dx, order=1)))
                if maxSlope > max_slope:
                    warnings.warn('Local slope '+str(maxSlope)+\
                            ' exceeds max_slope threshold')

                    # Truncate y to previous value of snapshot_indx
                    y = y[:snapshot_indx,:]

                    # Truncate times
                    self.snapshot_ts = self.snapshot_ts[:snapshot_indx]
                    self.tLen = self.snapshot_ts[-1] - self.t[0]
                    self.t = self.t[self.t <= self.tLen]
                    self.tNum = self.t.size

                    break

            if n+1 in nt_snapshots:
                # Find index of n in nt_snapshots
                snapshot_indx = np.nonzero(nt_snapshots ==
                        n+1)[0].item()
                y[snapshot_indx,:] = yn
                for key in terms:
                    PDEterms[key][snapshot_indx,:] = \
                            terms[key].transpose()

            # Check if maximum height is less than max_height
            if max_height != np.inf:
                maxHeight = np.max(yn)
                if maxHeight > max_height:
                    warnings.warn('Maximum height '+str(maxHeight)+\
                            ' exceeds max_height threshold')

                    # Truncate y to previous value of snapshot_indx
                    y = y[:snapshot_indx,:]

                    # Truncate times
                    self.snapshot_ts = self.snapshot_ts[:snapshot_indx]
                    self.tLen = self.snapshot_ts[-1] - self.t[0]
                    self.t = self.t[self.t <= self.tLen]
                    self.tNum = self.t.size

                    break

            # Check if wave has broken
            if self.breaking is not None:
                if self.breaking.breaking_condition(yn) > 0:
                    # Wave has broken

                    # Truncate y to previous value of snapshot_indx
                    y = y[:snapshot_indx,:]

                    # Truncate times
                    self.snapshot_ts = self.snapshot_ts[:snapshot_indx]
                    self.tLen = self.snapshot_ts[-1] - self.t[0]
                    self.t = self.t[self.t <= self.tLen]
                    self.tNum = self.t.size

                    break

        self.sol = y.transpose()
        self.PDEterms = PDEterms

        if tStep_stats:
            self.tStep_min = dt
            self.tStep_max = dt
            self.tStep_mean = dt

    def solve_system_rk3(self, max_height=np.inf, max_slope=np.inf,
            tStep_stats=False, *args, **kwargs):
        """Use 3rd-order Runge-Kutta method to solve the
        differential equation. If self.diffeq ==
        'KdVB', solve the KdV-Burgers equation; if self.diffeq ==
        'KdVNL', solve the nonlocal KdV equation."""

        # Number of stages
        s = 3

        # Butcher table weights
        b = np.empty(s)
        b[0]=1/6
        b[1]=1/6
        b[2]=2/3

        # Butcher table nodes
        c = np.empty(s)
        c[0]=0
        c[1]=1
        c[2]=1/2

        # RK matrix
        a = np.array([[0,0,0],[1,0,0],[1/4,1/4,0]])

        dt = self.dt

        nx = self.x.size
        nt = self.t.size
        nt_snapshots = self.snapshot_indxs

        y = np.empty((nt_snapshots.size,nx), dtype=np.float64)
        y[0,:] = self.y0

        if self.diffeq == 'KdVB':
            rhs_eqn = self._kdvb
        elif self.diffeq == 'KdVNL':
            rhs_eqn = self._kdvnl

        # Save the contributions of the individual terms
        PDEterms = {k: np.empty((nt_snapshots.size,nx),
            dtype=np.float64) for k in ['Change', 'Advection',
            'Dispersion', 'Current', 'Shoaling', 'Wind', 'Hyperviscosity']}
        terms = rhs_eqn(0, y[0,:], x=self.x, deriv_type=self.deriv_type,
                terms=True)[1]
        for key in terms:
            PDEterms[key][0,:] = terms[key]

        yn = y[0,:]

        # Filter in (spatial) frequency space
        if self.k_E_on_k_cutoff != 0:
            # Generate spatial FFT conjugate coordinate kappa' =
            # kappa/k_E
            # (Primes denote the nondim variables used throughout this solver)
            # Convert from numpy's wavenumber in cycles per x-unit to our
            # radians per x-unit by multiplying by 2*pi radians/cycle
            kappa_on_k_E = np.fft.fftfreq(self.xNum, self.dx)*2*np.pi

            with np.errstate(divide='ignore',invalid='ignore'):
                kappa_filter = (1-np.tanh(
                    (np.abs(kappa_on_k_E)-1/self.k_E_on_k_cutoff)/self.filter_width_on_k_E))/2
                # If a kappa falls exactly on 1/k_E_on_k_cutoff and
                # filter_width_on_k_E=0, it will return nan. Replace
                # this with 1/2
                kappa_filter = np.nan_to_num(kappa_filter,nan=1/2)

        for n in range(0,nt-1):

            # RK Stages
            k = np.zeros((yn.size,s))
            tn = n*dt
            for j in range(0,s):
              # Overwrite 'terms' so we only have the final version
              k[:,j], terms = rhs_eqn(tn+c[j]*dt,
                      yn+dt*np.dot(k,a[j,:]),
                      x=self.x, deriv_type=self.deriv_type,
                      terms=True)

            # Calculate next step
            yn = yn + dt*np.dot(k,b)

            # Filter in (spatial) frequency space
            if self.k_E_on_k_cutoff != 0:
                # Take spatial FFT \hat'{eta'} = \hat{eta'}*k_E
                # (Primes denote the nondim variables used throughout this solver)
                # (scale FFT by 1/N so the FFT of a sinusoid has unit amplitude;
                # this also gives it the same units as the continuous Fourier
                # Transform)
                yn_fourier = np.fft.fft(yn, axis=0)/self.xNum

                yn_fourier_filtered = yn_fourier*kappa_filter

                yn = np.real(np.fft.ifft(yn_fourier_filtered*self.xNum))

            # Check if maximum slope is less than max_slope
            if max_slope != np.inf:
                maxSlope = np.max(np.abs(
                    derivative(yn, dx=self.dx, order=1)))
                if maxSlope > max_slope:
                    warnings.warn('Local slope '+str(maxSlope)+\
                            ' exceeds max_slope threshold')

                    # Truncate y to previous value of snapshot_indx
                    y = y[:snapshot_indx,:]

                    # Truncate times
                    self.snapshot_ts = self.snapshot_ts[:snapshot_indx]
                    self.tLen = self.snapshot_ts[-1] - self.t[0]
                    self.t = self.t[self.t <= self.tLen]
                    self.tNum = self.t.size

                    break

            if n+1 in nt_snapshots:
                # Find index of n in nt_snapshots
                snapshot_indx = np.nonzero(nt_snapshots ==
                        n+1)[0].item()
                y[snapshot_indx,:] = yn
                for key in terms:
                    PDEterms[key][snapshot_indx,:] = \
                            terms[key].transpose()

            # Check if maximum height is less than max_height
            if max_height != np.inf:
                maxHeight = np.max(yn)
                if maxHeight > max_height:
                    warnings.warn('Maximum height '+str(maxHeight)+\
                            ' exceeds max_height threshold')

                    # Truncate y to previous value of snapshot_indx
                    y = y[:snapshot_indx,:]

                    # Truncate times
                    self.snapshot_ts = self.snapshot_ts[:snapshot_indx]
                    self.tLen = self.snapshot_ts[-1] - self.t[0]
                    self.t = self.t[self.t <= self.tLen]
                    self.tNum = self.t.size

                    break

            # Check if wave has broken
            if self.breaking is not None:
                if self.breaking.breaking_condition(yn) > 0:
                    # Wave has broken

                    # Truncate y to previous value of snapshot_indx
                    y = y[:snapshot_indx,:]

                    # Truncate times
                    self.snapshot_ts = self.snapshot_ts[:snapshot_indx]
                    self.tLen = self.snapshot_ts[-1] - self.t[0]
                    self.t = self.t[self.t <= self.tLen]
                    self.tNum = self.t.size

                    break

        self.sol = y.transpose()
        self.PDEterms = PDEterms

        if tStep_stats:
            self.tStep_min = dt
            self.tStep_max = dt
            self.tStep_mean = dt

    def solve_system_spectral(self, max_height=np.inf, max_slope=np.inf,
            full_comoving_frame=False, tStep_stats=False, *args, **kwargs):
        """Use a spectral method to solve the differential equation.
        This is currently only implemented for the KdV-Burgers equation
        so we must have self.diffeq == 'KdVB'."""

        # Note: The Dedalus solver appears to introduce some
        # non-determinism to the solution.

        from dedalus import public as de
        from dedalus.extras import flow_tools

        # Source: https://dedalus-project.readthedocs.io/en/latest/notebooks/dedalus_tutorial_problems_solvers.html

        # We need to transform the third order KdV-B equation to a
        # system of first order equations
        # A*d(u)/dt + F*ux + B*u*ux + C*uxxx = G*uxx
        # to
        # (A)           (-F ,G ,-C)           (u*ux)
        # (0)*d(U)/dt = (0  ,0  ,0)*d(U)/dx + (0)
        # (0)           (0  ,0  ,0)           (0)
        # with U = (u,ux,uxx).T
        # and initial conditions
        # U(x,0) = (u0, d(u0)/dx, d^2(u0)/dx^2)
        # If domain is not periodic, also impose (3) boundary conditions
        # (1,0,0)*U(xmin,t) = 0,
        # (0,1,0)*U(xmin,t) = 0,
        # (0,1,0)*U(xmax,t) = 0,

        # Biviscosity?
        bivisc_term = not np.isclose(self.H, 0)

        # Create problem
        if not bivisc_term:
            problem = de.IVP(self.domain, variables=['u', 'ux', 'uxx'])
        else:
            problem = de.IVP(self.domain, variables=['u', 'ux', 'uxx',
            'uxxx'])
            problem.parameters['H'] = self.H


        # Apply Dirichlet preconditioning
        problem.meta[:]['x']['dirichlet'] = True

        # Define parameters
        problem.parameters['A'] = self.A
        problem.parameters['B'] = self.B
        problem.parameters['C'] = self.C
        problem.parameters['F'] = self.F
        problem.parameters['G'] = self.G

        # Ramp the forcing
        if not np.isclose(self.t_ramp, 0):
            ramp = True
            problem.parameters['t_ramp'] = self.t_ramp
            problem.parameters['t_wind_start'] = self.t_wind_start
            def minOne(*args):
                value = args[0].value
                return np.minimum(1,value).astype('float')
            def minOne_gf(*args):
                return de.operators.GeneralFunction(self.domain, layout='g', func=minOne, args=args)
            de.operators.parseables['minOne'] = minOne_gf

            def heaviside(*args):
                value = args[0].value
                return np.heaviside(value,1).astype('float')
            def heaviside_gf(*args):
                return de.operators.GeneralFunction(self.domain, layout='g', func=heaviside, args=args)
            de.operators.parseables['heaviside'] = heaviside_gf

            ramp_term = "*minOne((t-t_wind_start)/t_ramp)*heaviside(t-t_wind_start)"
        elif not np.isclose(self.t_wind_start, 0):
            ramp = True
            problem.parameters['t_wind_start'] = self.t_wind_start
            def heaviside(*args):
                value = args[0].value
                return np.heaviside(value,1).astype('float')
            def heaviside_gf(*args):
                return de.operators.GeneralFunction(self.domain, layout='g', func=heaviside, args=args)
            de.operators.parseables['heaviside'] = heaviside_gf

            ramp_term = "heaviside(t-t_wind_start)"
        else:
            ramp = False

        # Main equation, with linear terms on the LHS and nonlinear terms on the RHS
        LHS_forcing = "F*dx(u) + C*dx(uxx)"
        RHS_forcing = "-B*u*ux"

        if bivisc_term:
            LHS_forcing += "+ H*dx(uxxx)"

        if self.diffeq == 'KdVB':
            if ramp:
                RHS_forcing += " + G*dx(ux)"+ramp_term
                wind_forcing = "- G*dx(ux)"+ramp_term
            else:
                LHS_forcing += " - G*dx(ux)"
                wind_forcing = "- G*dx(ux)"
        elif self.diffeq == 'KdVNL':
            dx = np.mean(self.dx)
            if not np.all(np.isclose(self.dx, dx)):
                # Rolling only makes sense if the points are equally spaced,
                # so assume they are equally spaced
                raise(ValueError('Can only apply KdVNL to using roll'+\
                        ' to evenly spaced data'))
            problem.parameters['shift'] = int(round(-self.psiP*self.wave_length/(2*np.pi)/dx))

            def roll(*args):
                field = args[0].data
                shift = args[1].value
                return np.roll(field, shift=shift, axis=-1).astype('float')
            def roll_gf(*args):
                return de.operators.GeneralFunction(self.domain, layout='g', func=roll, args=args)
            de.operators.parseables['roll'] = roll_gf

            if ramp:
                RHS_forcing += " + G*roll(ux,shift)"+ramp_term
                wind_forcing = "- G*roll(ux,shift)"+ramp_term
            else:
                RHS_forcing += " + G*roll(ux,shift)"
                wind_forcing = "- G*roll(ux,shift)"

        else:
            raise(ValueError("Spectral solver can only solve the"+\
                    " KdV-Burgers equation (self.diffeq='KdVB'),"+\
                    " but '"+self.diffeq+"' was passed"))

        eqn_string = LHS_forcing+" + A*dt(u)"+" = "+RHS_forcing
        problem.add_equation(eqn_string)

        # Auxiliary equations defining the first-order reduction
        problem.add_equation("ux - dx(u) = 0")
        problem.add_equation("uxx - dx(ux) = 0")
        if bivisc_term:
            problem.add_equation("uxxx - dx(uxx) = 0")

        if not self.periodic:
            # Dirichlet and Neumann boundary conditions (set u(xMax) = 0
            # since this is the upstream side)
            problem.add_bc('right(u) = 0')
            problem.add_bc('left(ux) = 0')
            problem.add_bc('right(ux) = 0')
            if bivisc_term:
                problem.add_bc('right(uxx) = 0')

        # Select timestepping method
        solver = problem.build_solver(de.timesteppers.RK443)

        # Reference local grid and state fields
        u = solver.state['u']
        ux = solver.state['ux']
        uxx = solver.state['uxx']
        if bivisc_term:
            uxxx = solver.state['uxxx']

        # Differentiate initial conditions and store results in
        # self.state
        u['g'] = self.y0

        u.differentiate('x', out=ux)
        ux.differentiate('x', out=uxx)
        if bivisc_term:
            uxx.differentiate('x', out=uxxx)

        # Stop stopping criteria
        solver.stop_sim_time = self.tLen
        solver.stop_wall_time = np.inf
        solver.stop_iteration = np.inf

        dt = self.dt

        # Save the snapshots
        # Since the evaluator requires a constant sim_dt, we need to
        # take the average dt form snapshot_ts; this is slightly less
        # flexible than allowing arbitrary snapshot_ts, but is required
        # to use dynamic timestepping
        snapshot_dt = (self.snapshot_ts[-1]-self.snapshot_ts[0])/\
                self.snapshot_ts.size

        # Define DictionaryHandler that keeps state
        from dedalus.core.evaluator import Handler
        class StatefulDictionaryHandler(Handler):
            """Handler that stores outputs in a stateful dictionary."""

            def __init__(self, *args, **kw):
                Handler.__init__(self, *args, **kw)
                self.fields = dict()

            def __getitem__(self, item):
                return self.fields[item]

            def process(self, **kw):
                """Reference fields from dictionary."""
                for task in self.tasks:
                    task['out'].set_scales(task['scales'], keep_data=True)
                    task['out'].require_layout(task['layout'])
                    if not task['name'] in self.fields:
                        self.fields[task['name']] = task['out'].data
                    else:
                        self.fields[task['name']] = np.vstack(
                                (self.fields[task['name']],
                                    task['out'].data))

        # Save the contributions of the individual terms
        analyzer = solver.evaluator.add_handler(StatefulDictionaryHandler(
            solver.domain, solver.evaluator.vars, sim_dt=snapshot_dt))
        analyzer.add_task("t", layout='g', name='t', scales=1)
        analyzer.add_task("u", layout='g', name='u', scales=1)
        analyzer.add_task(RHS_forcing+" - ("+LHS_forcing+")",
                layout='g', name='Change', scales=1)
        analyzer.add_task("B/A*u*ux", layout='g', name='Advection', scales=1)
        analyzer.add_task("C/A*dx(uxx)", layout='g', name='Dispersion', scales=1)
        analyzer.add_task("F/A*dx(u)", layout='g', name='Current', scales=1)
        analyzer.add_task("J/A*u", layout='g', name='Shoaling', scales=1)
        analyzer.add_task(wind_forcing, layout='g', name='Wind', scales=1)

        if bivisc_term:
            analyzer.add_task("H/A*dx(uxxx)", layout='g', name='Hyperviscosity', scales=1)
        else:
            analyzer.add_task("0", layout='g', name='Hyperviscosity', scales=1)

        # Add CFL condition to dynamically calculate dt
        if not self.periodic:
            safety = 0.3 # Use this for RK111 or SBDF1
        else:
#            safety = 2.0 # Use this for SBDF2
            safety = 8.0 # Use this for RK443
        CFL = flow_tools.CFL(solver, initial_dt=dt, safety=safety,
                             max_change=1.5, min_change=0.5)
        # The local velocity u=dx(phi)+O(eps) is equal also
        # u=eta+O(eps), so the velocity is equal to our primary field
        # eta (which is called 'u' here)
        CFL.add_velocity('u', axis=0)

        # Main loop
        mindt = np.inf
        maxdt = 0
        num_steps = 0
        total_time = 0
        while solver.ok:
            solver.step(dt)
            num_steps += 1
            total_time += dt
            if dt>maxdt:
                maxdt=dt
            if dt<mindt:
                mindt=dt

            # Check if maximum slope is less than max_slope
            if max_slope != np.inf:
                maxSlope = np.max(np.abs(u.differentiate('x')['g']))
                if maxSlope > max_slope:
                    warnings.warn('Local slope '+str(maxSlope)+\
                            ' exceeds max_slope threshold')

                    break

            # Check if maximum height is less than max_height
            if max_height != np.inf:
                maxHeight = np.max(u['g'])
                if maxHeight > max_height:
                    warnings.warn('Maximum height '+str(maxHeight)+\
                            ' exceeds max_height threshold')

                    # We want to save after reaching max height
                    solver.evaluator.evaluate_handlers([analyzer])

                    break

            # Check if wave has broken
            if self.breaking is not None:
                if self.breaking.breaking_condition(yn) > 0:
                    # Wave has broken

                    # We want to save after reaching max height
                    solver.evaluator.evaluate_handlers([analyzer])

                    break

            # Update dt
            dt = CFL.compute_dt()

        print('Mindt: '+str(mindt))
        print('Maxdt: '+str(maxdt))
        self.sol = analyzer['u'].transpose()
        self.PDEterms = {k : analyzer[k] for k in
                ['Change', 'Advection', 'Dispersion', 'Current',
                'Shoaling', 'Wind', 'Hyperviscosity']}
        self.snapshot_ts = analyzer['t'][:,0]
        self.tNum = self.snapshot_ts.size
        self.tLen = self.snapshot_ts[-1]

        if tStep_stats:
            self.tStep_min = mindt
            self.tStep_max = maxdt
            self.tStep_mean = total_time/num_steps

        if full_comoving_frame:
            # The frame for calculating PDEterms is only comoving with
            # the initial (unforced) velocity; if full_comoving_frame,
            # evaluate in the full, accelerating comoving frame so that
            # 'Current' and 'Change' are evaluated correctly and
            # 'Change' only reflects the shape change (in the full,
            # comoving frame)
            # Note: the terms are still plotted in the x-coordinates of
            # the original, unforced-comoving frame, so the peak is not
            # at x=0.
            self.PDEterms['Change'] += self.PDEterms['Current']
            height = np.amax(self.sol,axis=0)
            self.PDEterms['Current'] = self.PDEterms['Current']*height[:,None]/height[0]
            self.PDEterms['Change'] -= self.PDEterms['Current']

    def get_snapshots(self):
        """Get the snapshots at times set by set_snapshot_ts.

        Return snapshots at times specified by set_snapshot_ts (must be
        called first).

        Returns
        -------
        snapshots : numpy.ndarray, shape(x.size,t.size)
            An array with columns containing solution values over the
            spatial domain, and rows corresponding to different time
            snapshots.
        """
        return self.sol


    def skewness(self):
        """Get the skewness of the solution calculated with
        solve_system.

        Returns
        -------
        skewness : ndarray(t.size,)
            Returns the skewness calculated at each time step.
        """

        averageSolCubed = sp.integrate.trapz(
                sol**3,
                dx=self.dx,
                axis=0)/(self.xLen)
        averageSolSquared = sp.integrate.trapz(
                sol**2,
                dx=self.dx,
                axis=0)/(self.xLen)

        skewness = averageSolCubed/averageSolSquared**(3/2)

        return skewness


    def asymmetry(self):
        """Get the asymmetry of the solution calculated with
        solve_system.

        Returns
        -------
        asymmetry : ndarray(t.size,)
            Returns the asymmetry calculated at each time step.
        """

        # Calculate the hilbert transform
        # Confusingly, sp.signal.hilbert gives the analytic signal, x -> x + i*H(x)
        # so take the imaginary part
        solHilbert = np.imag(sp.signal.hilbert(sol,axis=0))

        averageHilbertCubed = sp.integrate.trapz(
                solHilbert**3,
                dx=self.dx,
                axis=0)/(self.xLen)
        averageSolSquared = sp.integrate.trapz(
                sol**2,
                dx=self.dx,
                axis=0)/(self.xLen)

        asymmetry = averageHilbertCubed/averageSolSquared**(3/2)

        return asymmetry

    def maximum(self):
        """Get the height of the function at each time step.

        Returns
        -------
        height : ndarray(t.size,)
            Returns the maximum calculated at each time step.
        """

        maximum = np.amax(self.sol, axis=0) - np.amin(self.sol, axis=0)

        return maximum

    def boost_to_lab_frame(self,boostVelocity=-1/6, *args, **kwargs):
        """
        Parameters
        ----------
        boostVelocity : float, 'kdv', or None
            The velocity of the initial, wave frame relative to the lab
            frame in units of [x]/[t]. 'kdv' boosts into the
            co-moving frame of the solution to the unforced KdV
            equation. Default is -1/6.

        Returns
        -------
        None
        """

        if boostVelocity == 'kdv':
            m = self.m
            height = self.height
            K = spec.ellipk(m)
            E = spec.ellipe(m)

            boostVelocity = -(self.F+2/3*self.B(-np.inf,0)*height/m\
                    *(1-1/2*m-3/2*E/K))/self.A(-np.inf,0)

        # Convert the physical velocity to a coordinate velocity
        coord_vel = boostVelocity/self.dx*self.dt

        sol = self.sol

        for time in range(sol.shape[1]):
            sol[:,time] = np.roll(sol[:,time],shift=int(round(coord_vel*time)))

        self.sol = sol

def convert_array_to_xarray(system, array, DataSet=False):

    # Hide solution outside of window
    system.set_x_window()
    xMasked = system.get_masked_x()

    # Normalize x by wavelength
    # Convert from x' = x*L_0 to x'/sqrt(mu) = x*L_0/L_0/h = x/h
    # (Primes denote the nondim variables used throughout this solver)
    xMasked = xMasked/np.sqrt(system.mu)

    # Extract snapshot times
    # Convert from t' = t*sqrt(g*h)/L_0 to t'/sqrt(mu) = t*sqrt(g/h)
    snapshot_ts = system.snapshot_ts/np.sqrt(system.mu)

    if not DataSet:
        # Package snapshots, xs, and ts together in a DataArray
        data = xr.DataArray(array,
                dims=('x/h','t*sqrt(g/h)'),
                coords=[xMasked, snapshot_ts])
    else:
        # Package snapshots, xs, and ts together in a DataSet
        data = xr.Dataset(data_vars={
            k : (('t*sqrt(g/h)','x/h'), v) for k,v in
            array.items()},
            coords={'x/h':xMasked, 't*sqrt(g/h)':snapshot_ts})

    # Remove data for x with masked values
    data = data.where(~np.isnan(data['x/h']),drop=True)

    return data

def default_solver(y0_func=None, solver='Builtin', ramp_wind=False,
        *args, **kwargs):

    forcing_type_dict = {'Jeffreys' : 'KdVB', 'GM' : 'KdVNL'}
    if 'forcing_type' in kwargs:
        kwargs['diffeq'] = forcing_type_dict[kwargs['forcing_type']]
    if 'xLen' not in kwargs and kwargs.get('wave_type') == 'cnoidal':
        kwargs['WaveType'] = kwargs['wave_type']
    if 'wave_length' not in kwargs and kwargs.get('wave_type') == \
            'solitary':
        kwargs['wave_length'] = np.inf
    if 'y0' not in kwargs and (kwargs.get('wave_type') == 'cnoidal' or
            kwargs.get('wave_type') == 'solitary'):
        kwargs['y0'] = 'kdv'
    if solver == 'Spectral':
        kwargs['spectral'] = True
    # Create KdV-Burgers or nonlocal KdV system
    solverSystem = kdvSystem(**kwargs)
    # Set spatial grid
    solverSystem.set_spatial_grid(**kwargs)
    # Set temporal grid
    solverSystem.set_temporal_grid(**kwargs)
    # Set initial conditions
    if callable(y0_func):
        solverSystem.set_initial_conditions(y0=y0_func(solverSystem.x), **kwargs)
    else:
        solverSystem.set_initial_conditions(**kwargs)
    # Add sponge layer
    solverSystem.add_sponge_layer(**kwargs)
    # Ramp up wind
    if ramp_wind and kwargs['wave_type'] == 'solitary' \
            and kwargs.get('t_ramp',None) is None:
        # It only makes sense to ramp up wind for a solitary wave since
        # it is localized
        solverSystem.ramp_wind()
    if kwargs.get('boostVelocity',None) is not None:
        # Boost to co-moving frame
        solverSystem.boost_frame(**kwargs)
    # Set snapshot times
    solverSystem.set_snapshot_ts(**kwargs)
    # Solve KdV-Burgers system
    if solver == 'Builtin':
        solverSystem.solve_system_builtin(**kwargs)
    elif solver == 'RK3':
        solverSystem.solve_system_rk3(**kwargs)
    elif solver == 'AB3':
        solverSystem.solve_system_ab3(**kwargs)
    elif solver == 'Spectral':
        solverSystem.solve_system_spectral(**kwargs)
    else:
        raise(ValueError("'solver' must be"+\
                " {'Builtin','RK3','AB3','Spectral'},"+\
                " but "+solver+" was provided"))

    # Convert back to non-normalized variables
    # Convert from eta' = eta/a = eta/h/eps to eta'*eps = eta/a*eps = eta/h
    # (Primes denote the nondim variables used throughout this solver)
    snapshots = solverSystem.get_snapshots()*solverSystem.eps

    # Extract xarray of data
    data = convert_array_to_xarray(solverSystem, snapshots)

    return data, solverSystem

def gen_trig_verf(save_prefix, nu_bi=1e-5):
    # Generate verification data by using sinusoidal initial conditions
    # with the Burgers equation
    NumWaves = 1
    xLen = 2*np.pi
    xNum = 64
    xs = np.linspace(0,xLen,num=xNum)
    wave_length = xLen/NumWaves
    WaveNum = 2*np.pi/wave_length
    y0_func = lambda x : np.sin(WaveNum*x)
    tNum_trig = {'Builtin': 501, 'RK3': 10**5}
    snapshot_fracs = np.arange(100)/99

    for nu_bi_val in [nu_bi, 0]:
        parameters = {
                'A' : 1,
                'B' : 0,
                'C' : 1/6, # C = 1/6*mu/eps, so this requires mu=eps
                'P' : 0,
                'nu_bi' : nu_bi_val,
                'eps' : 0.2,
                'mu' : 0.2,
                'wave_length' : wave_length,
                'mirror_domain' : True,
                }

        for solver in ['Builtin','RK3']:
            data, dataClass = default_solver(**parameters,
                wave_length=wave_length, xNum=xNum, xStep=None, y0_func = y0_func,
                tLen=(xLen/NumWaves)**3/(2*np.pi)**2*parameters['A']\
                        /parameters['C'],
                tNum=tNum_trig[solver],
                snapshot_fracs=snapshot_fracs,
                boostVelocity=0,
                solver=solver,
                )

            data_csv.save_data(data,
                    save_prefix+'TrigVerf-'+solver+'_nu_bi'+str(nu_bi_val),
                    **parameters, solver=solver, stack_coords = True)

def gen_long_verf(save_prefix, mu=0.8, nu_bi=1e-5):
    # Generate verification data by running a solitary wave profile
    # without forcing for a long time

    tLen = 50
    snapshot_fracs = np.array([0,1/3,2/3,1])
    full_snapshot_fracs = np.arange(100)/99


    for nu_bi_val in [nu_bi, 0]:
        for wave_type in ['solitary', 'cnoidal']:
            parameters = {
                    'mu' : mu,
                    'P' : 0,
                    'nu_bi' : nu_bi_val,
                    'wave_type' : wave_type,
                    'mirror_domain' : True,
                    }

            # Use default mu for solitary waves
            if wave_type == 'solitary':
                parameters.pop('mu')

            data, dataClass = default_solver(**parameters,
                    tLen=tLen,
                    snapshot_fracs=full_snapshot_fracs,
                    )

            # Get default mu for solitary waves
            if wave_type == 'solitary':
                parameters['mu'] = dataClass.mu

            data_csv.save_data(data,
                    save_prefix+'LongVerf_nu_bi'+str(nu_bi_val),
                    stack_coords = True, eps=dataClass.eps,
                    **parameters)

def gen_snapshots(save_prefix, eps=0.2, P=0.05, psiP=3/4*np.pi,
        nu_bi=1e-5):
    """ Generate snapshots for range of parameters. Save the results to
    the directory given by 'save_prefix'.

    Parameters
    ----------
    eps : float
        Nondimensional height a/h. Default is 0.2
    psiP : float
        Wind phase, in radians, for (GM) KdVNL equation. Default is
        3/4*pi.
    P : float
        Nondimensional pressure magnitude P/(rhoW*g*L_0). Default is
        0.05. Note: P should be O(1) since we already pulled out the
        epsilon-factor. However, the system is too numerically unstable
        to actually use P~1, so decrease it for stability
    nu_bi : float
        Nondimensional biviscosity needed for numerical stability.
        Default is 1e-5.
    """

    # Maximum height according to Brun, Mats K., and Henrik Kalisch. Anal. Math Phys. 8.1 (2018): 57-75.
    max_height = 0.6879/eps

    ramp_wind = True

    initial_peak = -20

    # Stop if wave breaks
    breaking_froude = 1

    for forcing_type in ['Jeffreys']:
        for wave_type in ['solitary']:
            if forcing_type == 'GM' and wave_type == 'solitary':
                # We don't need GM applied to solitary waves, as it
                # doesn't make as much sense
                continue
            for P_val in P*np.array([1,1/2,1/4,1/8,0,-1/8,-1/4,-1/2,-1]):

                for eps_val in eps*np.array([1]):
                    base_slope = 0.015

                    for slope in base_slope*np.array([5/3,4/3,1,2/3]):

                        # Generate default mu
                        mu = kdvSystem(eps=eps).mu
                        for counter, mu_val in enumerate(mu*np.array([1,7/8])):

                            # Use default mu for solitary waves
                            if wave_type == 'solitary':
                                if counter == 0:
                                    mu_val = mu
                                else:
                                    # Since solitary waves all use the same mu,
                                    # don't duplicate the calculation
                                    continue

                            gamma = slope/np.sqrt(mu_val)
                            min_depth = signature(kdvSystem.__init__).parameters['min_depth'].default

                            # Set domain length
                            x_flat_bottom = 20
                            x_flat_top = 20
                            xLen = x_flat_bottom + x_flat_top + \
                                    (1-min_depth)/gamma

                            # Put slope_break at x=0
                            xOffset = -xLen/2 + x_flat_bottom

                            # Approximate c by
                            # c'=c/sqrt(g*h_0)=sqrt(g*(h_0+H*eps))/sqrt(g*h_0)=1+H*eps/2
                            # (Primes denote the nondim variables used throughout this solver)
                            c0 = 1 + eps/2
                            beach_slope_top = (1-min_depth)/gamma
                            # Maximum tLen
                            tLen = (beach_slope_top-initial_peak)/c0

                            # Choose spatial step size to be exactly half the
                            # nominal step size
                            xLen_full = 2*xLen
                            convergence_steps = 2**2
                            xStep_nominal = signature(kdvSystem.set_spatial_grid).parameters['xStep'].default
                            xNum= convergence_steps*int(round(xLen_full/xStep_nominal/convergence_steps ))

                            parameters = {
                                    'eps' : eps_val,
                                    'mu' : mu_val,
                                    'P' : P_val,
                                    'nu_bi' : nu_bi,
                                    'wave_type' : wave_type,
                                    'forcing_type' : forcing_type,
                                    'ramp_wind' : ramp_wind,
                                    'psiP' : psiP,
                                    'max_xLen' : xLen,
                                    'xOffset' : xOffset,
                                    'xNum' : xNum,
                                    'xStep' : None,
                                    'max_height' : max_height,
                                    'initial_peak' : initial_peak,
                                    'tLen' : tLen,
                                    'mirror_domain' : True,
                                    'slope' : slope,
                                    'breaking_froude' : breaking_froude,
                                    'tStep_stats' : True,
                                    }

                            # Jeffreys does not just psiP
                            if forcing_type == 'Jeffreys':
                                parameters.pop('psiP')

                            # Run model
                            data, dataClass = default_solver(**parameters)

                            # Get default mu for solitary waves
                            if wave_type == 'solitary':
                                parameters['mu'] = dataClass.mu

                            if dataClass.mirror_domain_boundary is not None:
                                # Include mirror_domain_boundary
                                parameters['mirror_domain_boundary'] = dataClass.mirror_domain_boundary

                            # Save data
                            data_csv.save_data(data, save_prefix+'Snapshots',
                                    wave_length=dataClass.wave_length,
                                    stack_coords=True,
                                    **parameters, tStep_min = dataClass.tStep_min,
                                    tStep_max = dataClass.tStep_max, tStep_mean = dataClass.tStep_mean)

                            # Extract xarray of data
                            terms = convert_array_to_xarray(dataClass,
                                    dataClass.PDEterms, DataSet=True)

                            # Save individual terms of PDE
                            data_csv.save_data(terms[{'t*sqrt(g/h)':-1}],
                                    save_prefix+'Terms',
                                    wave_length=dataClass.wave_length,
                                    stack_coords=False,
                                    **parameters, tStep_min = dataClass.tStep_min,
                                    tStep_max = dataClass.tStep_max, tStep_mean = dataClass.tStep_mean)

def gen_knowles_validation(save_prefix, eps=0.1, P=0, nu_bi=1e-5):
    """ Compare to Knowles and Yeh 2018 (doi:10.1017/jfm.2018.395) for
    validation. Save the results to the directory given by
    'save_prefix'.

    Parameters
    ----------
    eps : float
        Nondimensional height a/h. Default is 0.1
    P : float
        Nondimensional pressure magnitude P/(rhoW*g*L_0). Default is
        0. Note: P should be O(1) since we already pulled out the
        epsilon-factor. However, the system is too numerically unstable
        to actually use P~1, so decrease it for stability
    nu_bi : float
        Nondimensional biviscosity needed for numerical stability.
        Default is 4e-3.
    """

    # Generate default mu
    mu = kdvSystem(eps=eps).mu

    # Knowles units
    h0_on_m = 1 # initial depth in meters
    g_sec_sq_on_m = 9.81 # gravity in meters per second

    # Conversion to my units
    h0_k_E = np.sqrt(mu)

    # Set domain parameters
    xNum = 2**11
    xOffset = -0
    # dx in meters
    xStep_on_m = 0.1
    xStep = xStep_on_m/h0_on_m*h0_k_E
    xLen = xNum*xStep

    min_depth_on_m = 0.06
    min_depth = min_depth_on_m/h0_on_m*h0_k_E

    initial_peak_on_m = -50
    initial_peak = initial_peak_on_m/h0_on_m*h0_k_E

    # Maximum tLen
    tLen_on_s = 28.21
    tLen = tLen_on_s*np.sqrt(g_sec_sq_on_m*h0_on_m)/h0_on_m*h0_k_E

    slope = 1/50
    # This value most closely matches (in an RMS sense) the matlab
    # smooth'ed piecewise linear function used by Knowles and Yeh
    slope_break_param = 112

    mirror_domain = True
    deriv_type = 'FFT'

    # Note: this is just for reference; we use nu_bi rather than
    # k_E_on_k_cutoff for consistency with our other runs

    # Calculate corresponding k_E_on_k_cutoff
    v_knowles = 1/2
    k_max_knowles_on_k_E = xNum/2*(2*np.pi/xLen)
    k_cutoff_on_k_E = v_knowles*k_max_knowles_on_k_E
    k_E_on_k_cutoff = 1/k_cutoff_on_k_E

    filter_width_on_k_E = 0

    parameters = {
            'eps' : eps,
            'P' : P,
            'nu_bi' : nu_bi,
#            'k_E_on_k_cutoff' : k_E_on_k_cutoff,
#            'filter_width_on_k_E' : k_E_on_k_cutoff,
            'wave_type' : 'solitary',
            'forcing_type' : 'Jeffreys',
            'xNum' : xNum,
            'xStep' : None,
            'max_xLen' : xLen,
            'xOffset' : xOffset,
            'tLen' : tLen,
            'initial_peak' : initial_peak,
            'slope' : slope,
            'slope_break_param' : slope_break_param,
            'min_depth' : min_depth,
            'mirror_domain' : mirror_domain,
            'deriv_type' : deriv_type,
            }

    # Run model
    data, dataClass = default_solver(**parameters)

    # Get default mu for solitary waves
    parameters['mu'] = dataClass.mu

    if dataClass.mirror_domain_boundary is not None:
        # Include mirror_domain_boundary
        parameters['mirror_domain_boundary'] = dataClass.mirror_domain_boundary

    # Save data
    data_csv.save_data(data, save_prefix+'Knowles-Validation',
            wave_length=dataClass.wave_length,
            **parameters, stack_coords=True)

def gen_knowles_findiff_validation(save_prefix, eps=0.1, P=0, nu_bi=1e-5):
    """ Compare to Knowles and Yeh 2018 (doi:10.1017/jfm.2018.395) for
    validation using finite difference. Save the results to the
    directory given by 'save_prefix'.

    Parameters
    ----------
    eps : float
        Nondimensional height a/h. Default is 0.1
    P : float
        Nondimensional pressure magnitude P/(rhoW*g*L_0). Default is
        0. Note: P should be O(1) since we already pulled out the
        epsilon-factor. However, the system is too numerically unstable
        to actually use P~1, so decrease it for stability
    nu_bi : float
        Nondimensional biviscosity needed for numerical stability.
        Default is 4e-3.
    """

    # Generate default mu
    mu = kdvSystem(eps=eps).mu

    # Knowles units
    h0_on_m = 1 # initial depth in meters
    g_sec_sq_on_m = 9.81 # gravity in meters per second

    # Conversion to my units
    h0_k_E = np.sqrt(mu)

    # Set domain parameters
    xNum = 2**11
    xOffset = -0
    # dx in meters
    xStep_on_m = 0.1
    xStep = xStep_on_m/h0_on_m*h0_k_E
    xLen = xNum*xStep

    min_depth_on_m = 0.06
    min_depth = min_depth_on_m/h0_on_m*h0_k_E

    initial_peak_on_m = -50
    initial_peak = initial_peak_on_m/h0_on_m*h0_k_E

    # Maximum tLen
    tLen_on_s = 28.21
    tLen = tLen_on_s*np.sqrt(g_sec_sq_on_m*h0_on_m)/h0_on_m*h0_k_E

    slope = 1/50
    # This value most closely matches (in an RMS sense) the matlab
    # smooth'ed piecewise linear function used by Knowles and Yeh
    slope_break_param = 112

    mirror_domain = True

    # Note: this is just for reference; we use nu_bi rather than
    # k_E_on_k_cutoff for consistency with our other runs

    # Calculate corresponding k_E_on_k_cutoff
    v_knowles = 1/2
    k_max_knowles_on_k_E = xNum/2*(2*np.pi/xLen)
    k_cutoff_on_k_E = v_knowles*k_max_knowles_on_k_E
    k_E_on_k_cutoff = 1/k_cutoff_on_k_E

    filter_width_on_k_E = 0

    parameters = {
            'eps' : eps,
            'P' : P,
            'nu_bi' : nu_bi,
            'wave_type' : 'solitary',
            'forcing_type' : 'Jeffreys',
            'max_xLen' : xLen,
            'xOffset' : xOffset,
            'tLen' : tLen,
            'initial_peak' : initial_peak,
            'slope' : slope,
            'slope_break_param' : slope_break_param,
            'min_depth' : min_depth,
            'mirror_domain' : mirror_domain,
            }

    # Run model
    data, dataClass = default_solver(**parameters)

    # Get default mu for solitary waves
    parameters['mu'] = dataClass.mu

    if dataClass.mirror_domain_boundary is not None:
        # Include mirror_domain_boundary
        parameters['mirror_domain_boundary'] = dataClass.mirror_domain_boundary

    # Save data
    data_csv.save_data(data, save_prefix+'Knowles-Findiff-Validation',
            wave_length=dataClass.wave_length,
            **parameters, stack_coords=True)

def gen_convergence_validation(save_prefix, eps=0.2, P=0.05, psiP=3/4*np.pi,
        nu_bi=1e-5):
    """ Halve the spatial step size to show the simulation has
    converged.

    Parameters
    ----------
    eps : float
        Nondimensional height a/h. Default is 0.2
    psiP : float
        Wind phase, in radians, for (GM) KdVNL equation. Default is
        3/4*pi.
    P : float
        Nondimensional pressure magnitude P/(rhoW*g*L_0). Default is
        0.05. Note: P should be O(1) since we already pulled out the
        epsilon-factor. However, the system is too numerically unstable
        to actually use P~1, so decrease it for stability
    nu_bi : float
        Nondimensional biviscosity needed for numerical stability.
        Default is 1e-5.
    """

    # Maximum height according to Brun, Mats K., and Henrik Kalisch. Anal. Math Phys. 8.1 (2018): 57-75.
    max_height = 0.6879/eps

    forcing_type = 'Jeffreys'
    wave_type = 'solitary'

    ramp_wind = True

    initial_peak = -20

    # Stop if wave breaks
    breaking_froude = 1

    refinement_filenames = ['Convergence-Validation-Extra-Coarse',
            'Convergence-Validation-Coarse', 'Convergence-Validation-Medium']
    for refinement_indx, grid_refinement_ratio in enumerate([8,4,2]):
        for P_val in P*np.array([1,1/2,1/4,1/8,0,-1/8,-1/4,-1/2,-1]):

            for eps_val in eps*np.array([1]):
                base_slope = 0.015

                for slope in base_slope*np.array([5/3,4/3,1,2/3]):

                    # Generate default mu
                    mu = kdvSystem(eps=eps).mu
                    for counter, mu_val in enumerate(mu*np.array([1])):

                        # Use default mu for solitary waves
                        if wave_type == 'solitary':
                            if counter == 0:
                                mu_val = mu
                            else:
                                # Since solitary waves all use the same mu,
                                # don't duplicate the calculation
                                continue

                        gamma = slope/np.sqrt(mu_val)
                        min_depth = signature(kdvSystem.__init__).parameters['min_depth'].default

                        # Set domain length
                        x_flat_bottom = 20
                        x_flat_top = 20
                        xLen = x_flat_bottom + x_flat_top + \
                                (1-min_depth)/gamma

                        # Choose spatial step size to be exactly half the
                        # nominal step size
                        xLen_full = 2*xLen
                        xStep_nominal = signature(kdvSystem.set_spatial_grid).parameters['xStep'].default
                        xNum_nominal = int(round(xLen_full/xStep_nominal))
                        dx_nominal = xLen_full / xNum_nominal
                        xStep = dx_nominal*grid_refinement_ratio

                        # Put slope_break at x=0
                        xOffset = -xLen/2 + x_flat_bottom

                        # Approximate c by
                        # c'=c/sqrt(g*h_0)=sqrt(g*(h_0+H*eps))/sqrt(g*h_0)=1+H*eps/2
                        # (Primes denote the nondim variables used throughout this solver)
                        c0 = 1 + eps/2
                        beach_slope_top = (1-min_depth)/gamma
                        # Maximum tLen
                        tLen = (beach_slope_top-initial_peak)/c0

                        # Choose temporal step size to be exactly (1/2)**4
                        # the nominal step size
                        tNum_nominal = int(1/240*tLen/(xLen_full/xNum_nominal)**4)
                        tNum = (tNum_nominal-1)*2**4+1

                        # Save same snapshots as nominal
                        t_nominal = np.linspace(0, tLen, tNum_nominal)

                        snapshot_indxs_nominal = np.arange(start=0, stop=tNum_nominal,
                                step=max(1,int(tNum_nominal/xNum_nominal)))
                        if tNum_nominal-1 not in snapshot_indxs_nominal:
                            snapshot_indxs_nominal = np.append(snapshot_indxs_nominal, tNum_nominal-1)
                        snapshot_ts_nominal = np.array(t_nominal)[snapshot_indxs_nominal]

                        parameters = {
                                'eps' : eps_val,
                                'mu' : mu_val,
                                'P' : P_val,
                                'nu_bi' : nu_bi,
                                'wave_type' : wave_type,
                                'forcing_type' : forcing_type,
                                'ramp_wind' : ramp_wind,
                                'psiP' : psiP,
                                'max_xLen' : xLen,
                                'xOffset' : xOffset,
                                'xStep' : xStep,
                                'tNum' : tNum,
                                'snapshot_fracs' : None,
                                'snapshot_ts' : snapshot_ts_nominal,
                                'max_height' : max_height,
                                'initial_peak' : initial_peak,
                                'tLen' : tLen,
                                'mirror_domain' : True,
                                'slope' : slope,
                                'breaking_froude' : breaking_froude,
                                }

                        # Jeffreys does not just psiP
                        parameters.pop('psiP')

                        # Run model
                        data, dataClass = default_solver(**parameters)

                        # Get default mu for solitary waves
                        parameters['mu'] = dataClass.mu

                        if dataClass.mirror_domain_boundary is not None:
                            # Include mirror_domain_boundary
                            parameters['mirror_domain_boundary'] = dataClass.mirror_domain_boundary

                        # Remove snapshot_ts and snapshot_fracs from parameters
                        parameters.pop('snapshot_ts')
                        parameters.pop('snapshot_fracs')

                        # Save data
                        data_csv.save_data(data, save_prefix+refinement_filenames[refinement_indx],
                                wave_length=dataClass.wave_length,
                                stack_coords=True,
                                **parameters)

def gen_flat_bottom_comoving_validation(save_prefix, eps=0.2, P=0,
        nu_bi=1e-5):
    """ Generate an unforced solitary wave propagating over a flat
    bottom in a comoving reference frame. Save the results to the
    directory given by 'save_prefix'.

    Parameters
    ----------
    eps : float
        Nondimensional height a/h. Default is 0.2
    P : float
        Nondimensional pressure magnitude P/(rhoW*g*L_0). Default is
        0. Note: P should be O(1) since we already pulled out the
        epsilon-factor. However, the system is too numerically unstable
        to actually use P~1, so decrease it for stability
    nu_bi : float
        Nondimensional biviscosity needed for numerical stability.
        Default is 1e-5.
    """

    tLen = 39
    xLen = 25
    mirror_domain = True
    deriv_type = 'periodic_fd'
    slope = 0

    F = -eps/2

    # Stop if wave breaks
    breaking_froude = 1

    parameters = {
            'eps' : eps,
            'P' : P,
            'F' : F,
            'nu_bi' : nu_bi,
            'wave_type' : 'solitary',
            'forcing_type' : 'Jeffreys',
            'tLen' : tLen,
            'max_xLen' : xLen,
            'slope' : slope,
            'mirror_domain' : mirror_domain,
            'deriv_type' : deriv_type,
            'breaking_froude' : breaking_froude,
            }

    # Run model
    data, dataClass = default_solver(**parameters)

    # Get default mu for solitary waves
    parameters['mu'] = dataClass.mu

    if dataClass.mirror_domain_boundary is not None:
        # Include mirror_domain_boundary
        parameters['mirror_domain_boundary'] = dataClass.mirror_domain_boundary

    # Save data
    data_csv.save_data(data, save_prefix+'Flat-Bottom-Comoving-Validation',
            wave_length=dataClass.wave_length,
            **parameters, stack_coords=True)

def gen_flat_bottom_knowles_validation(save_prefix, eps=0.1, P=0,
        nu_bi=1e-5):
    """ Generate an unforced solitary wave propagating over a flat
    bottom for comparison with Knowles and Yeh 2018
    (doi:10.1017/jfm.2018.395) for validation. Save the results to the
    directory given by 'save_prefix'.

    Parameters
    ----------
    eps : float
        Nondimensional height a/h. Default is 0.1
    P : float
        Nondimensional pressure magnitude P/(rhoW*g*L_0). Default is
        0. Note: P should be O(1) since we already pulled out the
        epsilon-factor. However, the system is too numerically unstable
        to actually use P~1, so decrease it for stability
    nu_bi : float
        Nondimensional biviscosity needed for numerical stability.
        Default is 1e-5.
    """

    # Generate default mu
    mu = kdvSystem(eps=eps).mu

    # Knowles units
    h0_on_m = 1 # initial depth in meters
    g_sec_sq_on_m = 9.81 # gravity in meters per second

    # Conversion to my units
    h0_k_E = np.sqrt(mu)

    # Set domain parameters
    xNum = 2**11
    xOffset = -0
    # dx in meters
    xStep_on_m = 0.1
    xStep = xStep_on_m/h0_on_m*h0_k_E
    xLen = xNum*xStep

    min_depth_on_m = 0.06
    min_depth = min_depth_on_m/h0_on_m*h0_k_E

    initial_peak_on_m = -50
    initial_peak = initial_peak_on_m/h0_on_m*h0_k_E

    # Maximum tLen
    tLen_on_s = 28.21
    tLen = tLen_on_s*np.sqrt(g_sec_sq_on_m*h0_on_m)/h0_on_m*h0_k_E

    slope = 0

    mirror_domain = True
    deriv_type = 'FFT'

    # Note: this is just for reference; we use nu_bi rather than
    # k_E_on_k_cutoff for consistency with our other runs

    # Calculate corresponding k_E_on_k_cutoff
    v_knowles = 1/2
    k_max_knowles_on_k_E = xNum/2*(2*np.pi/xLen)
    k_cutoff_on_k_E = v_knowles*k_max_knowles_on_k_E
    k_E_on_k_cutoff = 1/k_cutoff_on_k_E

    filter_width_on_k_E = 0

    parameters = {
            'eps' : eps,
            'P' : P,
            'nu_bi' : nu_bi,
#            'k_E_on_k_cutoff' : k_E_on_k_cutoff,
#            'filter_width_on_k_E' : filter_width_on_k_E,
            'wave_type' : 'solitary',
            'forcing_type' : 'Jeffreys',
            'xNum' : xNum,
            'xStep' : None,
            'max_xLen' : xLen,
            'xOffset' : xOffset,
            'tLen' : tLen,
            'initial_peak' : initial_peak,
            'slope' : slope,
            'min_depth' : min_depth,
            'mirror_domain' : mirror_domain,
            'deriv_type' : deriv_type,
            }

    # Run model
    data, dataClass = default_solver(**parameters)

    # Get default mu for solitary waves
    parameters['mu'] = dataClass.mu

    if dataClass.mirror_domain_boundary is not None:
        # Include mirror_domain_boundary
        parameters['mirror_domain_boundary'] = dataClass.mirror_domain_boundary

    # Save data
    data_csv.save_data(data, save_prefix+'Flat-Bottom-Knowles-Validation',
            wave_length=dataClass.wave_length,
            **parameters, stack_coords=True)

def gen_flat_bottom_forced_validation(save_prefix, eps=0.2,
        P=0.05, nu_bi=1e-5):
    """ Generate a forced solitary wave propagating over a flat
    bottom in a comoving reference frame. Save the results to the
    directory given by 'save_prefix'.

    Parameters
    ----------
    eps : float
        Nondimensional height a/h. Default is 0.2
    P : float
        Nondimensional pressure magnitude P/(rhoW*g*L_0). Default is
        0.05. Note: P should be O(1) since we already pulled out the
        epsilon-factor. However, the system is too numerically unstable
        to actually use P~1, so decrease it for stability
    nu_bi : float
        Nondimensional biviscosity needed for numerical stability.
        Default is 1e-5.
    """

    tLen = 30
    xLen = 25
    mirror_domain = True
    deriv_type = 'periodic_fd'
    slope = 0

    # Stop if wave breaks
    breaking_froude = 1

    F = -eps/2
    for P_val in P*np.array([1,0.5,0,-0.5,-1]):

        parameters = {
                'eps' : eps,
                'P' : P_val,
                'F' : F,
                'nu_bi' : nu_bi,
                'wave_type' : 'solitary',
                'forcing_type' : 'Jeffreys',
                'tLen' : tLen,
                'max_xLen' : xLen,
                'slope' : slope,
                'mirror_domain' : mirror_domain,
                'deriv_type' : deriv_type,
                'breaking_froude' : breaking_froude,
                }

        # Run model
        data, dataClass = default_solver(**parameters)

        # Get default mu for solitary waves
        parameters['mu'] = dataClass.mu

        if dataClass.mirror_domain_boundary is not None:
            # Include mirror_domain_boundary
            parameters['mirror_domain_boundary'] = dataClass.mirror_domain_boundary

        # Save data
        data_csv.save_data(data, save_prefix+'Flat-Bottom-Forced-Validation',
                wave_length=dataClass.wave_length,
                **parameters, stack_coords=True)

def gen_flat_bottom_boundary_validation(save_prefix, eps=0.2):
    """ Generate a forced solitary wave propagating over a flat
    bottom that wraps many times to check the boundary conditions. Save
    the results to the directory given by 'save_prefix'.

    Parameters
    ----------
    eps : float
        Nondimensional height a/h. Default is 0.2
    """

    xLen = 10
    speed = 1 + eps/2
    tLen = (2*xLen)/speed*2*10
    mirror_domain = True
    initial_peak = -5
    slope = 0
    P = 0

    parameters = {
            'eps' : eps,
            'wave_type' : 'solitary',
            'forcing_type' : 'Jeffreys',
            'P' : P,
            'tLen' : tLen,
            'max_xLen' : xLen,
            'initial_peak' : initial_peak,
            'slope' : slope,
            'mirror_domain' : mirror_domain,
            }

    # Run model
    data, dataClass = default_solver(**parameters)

    # Get default mu for solitary waves
    parameters['mu'] = dataClass.mu

    if dataClass.mirror_domain_boundary is not None:
        # Include mirror_domain_boundary
        parameters['mirror_domain_boundary'] = dataClass.mirror_domain_boundary

    # Save data
    data_csv.save_data(data, save_prefix+'Flat-Bottom-Boundary-Validation',
            wave_length=dataClass.wave_length,
            **parameters, stack_coords=True)

def gen_greens_law_validation(save_prefix, eps=0.2, P=0, nu_bi=0):
    """ Generate an unforced solitary wave propagating on a slope
    without nonlinearity or dispersion to verify Green's law. Save the
    results to the directory given by 'save_prefix'.

    Parameters
    ----------
    eps : float
        Nondimensional height a/h. Default is 0.2
    P : float
        Nondimensional pressure magnitude P*k_E/(rhoW*g). Default is
        0. Note: P should be O(1) since we already pulled out the
        epsilon-factor. However, the system is too numerically unstable
        to actually use P~1, so decrease it for stability
    nu_bi : float
        Nondimensional biviscosity needed for numerical stability.
        Default is 0.
    """

    C = 0
    B = 0

    xLen = 40
    slope = 0.015
    tLen = 20

    initial_peak = -5

    # Stop if wave breaks
    breaking_froude = 1

    parameters = {
            'solver' : 'RK3',
            'eps' : eps,
            'P' : P,
            'max_xLen' : xLen,
            'nu_bi' : nu_bi,
            'slope' : slope,
            'wave_type' : 'solitary',
            'wave_length' : np.inf,
            'initial_peak' : initial_peak,
            'tLen' : tLen,
            'breaking_froude' : breaking_froude,
            }

    # Generate initial condition
    solverSystem = kdvSystem(**parameters)
    solverSystem.set_spatial_grid(**parameters)
    solverSystem.set_initial_conditions(**parameters)

    # Update with actual parameters
    parameters['B'] = B
    parameters['C'] = C
    parameters.pop('wave_length')
    parameters['y0'] = solverSystem.y0

    # Run model
    data, dataClass = default_solver(**parameters)

    parameters.pop('y0')
    # Get default mu for solitary waves
    parameters['mu'] = dataClass.mu

    if dataClass.mirror_domain_boundary is not None:
        # Include mirror_domain_boundary
        parameters['mirror_domain_boundary'] = dataClass.mirror_domain_boundary

    # Save data
    data_csv.save_data(data, save_prefix+'Greens-Law-Validation',
            wave_length=dataClass.wave_length,
            **parameters, stack_coords=True)

def gen_shoaling_rate_validation(save_prefix, eps=0.2):
    """ Generate an unforced solitary wave propagating on a slope with
    different wave heights and slopes. Save the results to the
    directory given by 'save_prefix'.

    Parameters
    ----------
    eps : float
        Nondimensional height a/h. Default is 0.2

    """

    tLen = 50

    # Stop if wave breaks
    breaking_froude = 1

    for eps_val in eps*np.array([1, 1/4]):
        # Generate default mu
        mu = kdvSystem(eps=eps_val).mu

        for slope in [0.003, 0.01]:

            gamma = slope/np.sqrt(mu)
            min_depth = signature(kdvSystem.__init__).parameters['min_depth'].default

            # Set domain length
            initial_peak = -5
            x_flat_bottom = 5
            x_flat_top = 5
            xLen = x_flat_bottom + x_flat_top + \
                    (1-min_depth)/gamma
            # Put slope_break at x=0
            xOffset = -xLen/2 + x_flat_bottom

            parameters = {
                    'solver' : 'RK3',
                    'eps' : eps_val,
                    'max_xLen' : xLen,
                    'slope' : slope,
                    'wave_type' : 'solitary',
                    'wave_length' : np.inf,
                    'initial_peak' : initial_peak,
                    'tLen' : tLen,
                    'breaking_froude' : breaking_froude,
                    }

            # Run model
            data, dataClass = default_solver(**parameters)

            # Get default mu for solitary waves
            parameters['mu'] = dataClass.mu

            if dataClass.mirror_domain_boundary is not None:
                # Include mirror_domain_boundary
                parameters['mirror_domain_boundary'] = dataClass.mirror_domain_boundary

            # Save data
            data_csv.save_data(data, save_prefix+'Shoaling-Rate-Validation',
                    **parameters, stack_coords=True)

def gen_depth_varying(save_prefix, eps=0.2, mu=0.6, P=0.05, psiP=3/4*np.pi,
        nu_bi=1e-5, forcing_type='Jeffreys'):

    # Linearly space khs
    kh_vals = np.sqrt(mu)*np.linspace(1,np.sqrt(2),num=30)
    # Don't include kh = eps*3/2 (solitary wave) since cnoidal waves
    # have num_waves=2 but cnoidal wave has num_waves=1
    kh_vals = kh_vals[1:]
    mu_vals = kh_vals**2

    for mu_val in mu_vals:
        parameters = {
                'eps' : eps,
                'mu' : mu_val,
                'wave_type' : 'cnoidal',
                'forcing_type' : forcing_type,
                'P' : P,
                'psiP' : psiP,
                'nu_bi' : nu_bi,
                'mirror_domain' : True,
                }

        # Jeffreys does not just psiP
        if forcing_type == 'Jeffreys':
            parameters.pop('psiP')

        # Run model
        data, dataClass = default_solver(**parameters, tLen=3)

        # Save data
        data_csv.save_data(data, save_prefix+'DepthVarying',
                wave_length=dataClass.wave_length,
                **parameters, stack_coords=True)

def gen_press_varying(save_prefix, eps=0.2, mu=0.8, P=0.05, psiP=3/4*np.pi,
        nu_bi=1e-5, forcing_type='Jeffreys'):

    # Linearly space Ps
    P_vals = P*np.linspace(-1,1,num=30)

    for P_val in P_vals:
        for wave_type in ['solitary','cnoidal']:
            parameters = {
                    'eps' : eps,
                    'mu' : mu,
                    'wave_type' : wave_type,
                    'forcing_type' : forcing_type,
                    'P' : P_val,
                    'psiP' : psiP,
                    'nu_bi' : nu_bi,
                    'mirror_domain' : True,
                    }

            # Jeffreys does not just psiP
            if forcing_type == 'Jeffreys':
                parameters.pop('psiP')

            # Use default mu for solitary waves
            if wave_type == 'solitary':
                parameters.pop('mu')

            # Run model
            data, dataClass = default_solver(**parameters, tLen=3)

            # Save data
            data_csv.save_data(data, save_prefix+'PressVarying',
                    wave_length=dataClass.wave_length,
                    **parameters, stack_coords=True)

def gen_biviscosity_variation(save_prefix, eps=0.2, mu=0.8, P=0, psiP=3/4*np.pi,
        nu_bi=1e-5, forcing_type='Jeffreys', wave_type='cnoidal'):

    nu_bi_vals = np.vectorize(round_sig_figs)(nu_bi*np.logspace(-2,1,4),3)
    # Also include nu_bi=0
    nu_bi_vals = np.insert(nu_bi_vals, 0, 0)

    for nu_bi_val in nu_bi_vals:

       parameters = {
               'eps' : eps,
               'mu' : mu,
               'wave_type' : wave_type,
               'forcing_type' : forcing_type,
               'P' : P,
               'psiP' : psiP,
               'nu_bi' : nu_bi_val,
               'mirror_domain' : True,
               }

       # Jeffreys does not just psiP
       if forcing_type == 'Jeffreys':
           parameters.pop('psiP')

       # Use default mu for solitary waves
       if wave_type == 'solitary':
           parameters.pop('mu')

       # Run model
       data, dataClass = default_solver(**parameters)

       # Get default mu for solitary waves
       if wave_type == 'solitary':
           parameters['mu'] = dataClass.mu

       # Save data
       data_csv.save_data(data,
               save_prefix+'Biviscosity_nubi'+str(nu_bi_val),
               wave_length=dataClass.wave_length,
               **parameters, stack_coords=True)

def gen_decaying_no_nu_bi(save_prefix, eps=0.2, mu=0.8, P=0.05,
        psiP=3/4*np.pi, nu_bi=0, forcing_type='Jeffreys',
        wave_type='cnoidal'):

     for P_val in P*np.array([-1,-0.5,0]):

         for mu_val in mu*np.array([1,7/8]):

             parameters = {
                     'eps' : eps,
                     'mu' : mu_val,
                     'wave_type' : wave_type,
                     'forcing_type' : forcing_type,
                     'P' : P_val,
                     'psiP' : psiP,
                     'nu_bi' : nu_bi,
                     'mirror_domain' : True,
                     }

             # Jeffreys does not just psiP
             if forcing_type == 'Jeffreys':
                 parameters.pop('psiP')

             # Use default mu for solitary waves
             if wave_type == 'solitary':
                 parameters.pop('mu')

             # Run model
             data, dataClass = default_solver(**parameters)

             # Get default mu for solitary waves
             if wave_type == 'solitary':
                 parameters['mu'] = dataClass.mu

             # Save data
             data_csv.save_data(data, save_prefix+'Decaying-no-NuBi',
                     wave_length=dataClass.wave_length,
                     **parameters, stack_coords=True)

             if wave_type == 'solitary':
                 # We don't use mu for solitary waves, so break
                 # after a single run (since changing mu won't
                 # affect the output)
                 break

def gen_validity_domain(save_prefix, eps=0.2, mu=0.8, P=0.05, psiP=3/4*np.pi,
        nu_bi=1e-5, xStep=1e-1, tStep=1e-2, max_tLen=100,
        max_slope=10000):

    nu_bi_vals = np.array([0])
    xStep_vals = np.vectorize(round_sig_figs)(xStep*np.logspace(0,2,4),3)
    tNum_vals = np.ceil((max_tLen/tStep*np.logspace(-1,1,5))).astype(int)

    parameter_array = np.einsum('i,j,k',xStep_vals,tNum_vals,nu_bi_vals)

    for forcing_type in ['Jeffreys']:
        for wave_type in ['solitary']:
            if forcing_type == 'GM' and wave_type == 'solitary':
                # We don't need GM applied to solitary waves, as it
                # doesn't make as much sense
                continue
            for mu_counter, mu_val in enumerate(mu*np.array([1])):

                metrics = xr.Dataset(
                        data_vars={
                    'Stopping time' : (('xStep', 'tNum', 'nu_bi'),
                        np.zeros(parameter_array.shape)),
                    'Normalized RMS change' : (('xStep', 'tNum', 'nu_bi'),
                        np.zeros(parameter_array.shape)),
                    },
                    coords={'xStep':xStep_vals, 'tNum':tNum_vals,
                        'nu_bi':nu_bi_vals})

                for xStep_counter, xStep_val in enumerate(xStep_vals):
                    for tNum_counter, tNum_val in enumerate(tNum_vals):
                        for nu_bi_counter, nu_bi_val in enumerate(nu_bi_vals):

                            parameters = {
                                    'tLen' : max_tLen,
                                    'xStep' : xStep_val,
                                    'tNum' : tNum_val,
                                    'eps' : eps,
                                    'mu' : mu_val,
                                    'wave_type' : wave_type,
                                    'forcing_type' : forcing_type,
                                    'P' : P,
                                    'psiP' : psiP,
                                    'nu_bi' : nu_bi_val,
                                    'max_slope' : max_slope,
                                    'mirror_domain' : True,
                                    }

                            # Jeffreys does not just psiP
                            if forcing_type == 'Jeffreys':
                                parameters.pop('psiP')

                            # Use default mu for solitary waves
                            if wave_type == 'solitary':
                                if mu_counter == 0:
                                    parameters.pop('mu')
                                else:
                                    # Since solitary waves all use the same mu,
                                    # don't duplicate the calculation
                                    continue

                            # Suppress warnings
                            warnings.filterwarnings("ignore")

                            # Run model
                            data, dataClass = default_solver(**parameters)

                            # Un-suppress warnings
                            warnings.resetwarnings()

                            # Get default mu for solitary waves
                            if wave_type == 'solitary':
                                parameters['mu'] = dataClass.mu

                            # Check what the final time was
                            metrics['Stopping time'][{'xStep':xStep_counter,
                                        'tNum':tNum_counter,
                                        'nu_bi':nu_bi_counter}] = \
                                                dataClass.tLen

                            # Calculate the normalized RMS change from
                            # the initial profile

                            # Subtract last time from first time
                            difference = data[{'t*sqrt(g/h)':-1}] - \
                                    data[{'t*sqrt(g/h)':0}]

                            # Take the L2 norm
                            L2diff = scipy.integrate.trapz(difference**2, dx=dataClass.dx,
                                    axis=0)/(dataClass.xLen)

                            # Normalize by the original L2 norm
                            L2orig = scipy.integrate.trapz(
                                    data[{'t*sqrt(g/h)':0}]**2, dx=dataClass.dx,
                                    axis=0)/(dataClass.xLen)
                            L2ratio = np.sqrt(L2diff/L2orig)

                            metrics['Normalized RMS change']\
                                    [{'xStep':xStep_counter,
                                        'tNum':tNum_counter,
                                        'nu_bi':nu_bi_counter}] = L2ratio

                # Replace tNum with tStep
                metrics = metrics.assign_coords({'tStep':
                    metrics['tNum']/max_tLen})
                metrics = metrics.swap_dims({'tNum' : 'tStep'})
                metrics = metrics.drop_vars('tNum')

                # Save data
                data_csv.save_data(metrics, save_prefix+'Metrics',
                        wave_length=dataClass.wave_length,
                        **parameters, stack_coords=False)

def main():
    save_prefix = '../Data/Raw/'

    callable_functions = {
#            'trig_verf' : gen_trig_verf,
#            'long_verf' : gen_long_verf,
            'snapshots' : gen_snapshots,
            'knowles_validation' : gen_knowles_validation,
            'knowles_findiff_validation' : gen_knowles_findiff_validation,
            'convergence_validation' : gen_convergence_validation,
            'flat_bottom_comoving_validation' : gen_flat_bottom_comoving_validation,
            'flat_bottom_knowles_validation' : gen_flat_bottom_knowles_validation,
            'flat_bottom_forced_validation' : gen_flat_bottom_forced_validation,
            'flat_bottom_boundary_validation' : gen_flat_bottom_boundary_validation,
            'greens_law_validation' : gen_greens_law_validation,
            'shoaling_rate_validation' : gen_shoaling_rate_validation,
#            'depth_varying' : gen_depth_varying,
#            'press_varying' : gen_press_varying,
#            'biviscosity' : gen_biviscosity_variation,
#            'decaying_no_nu_bi' : gen_decaying_no_nu_bi,
#            'validity_domain' : gen_validity_domain,
            }

    if len(sys.argv) == 1:
        # No option provided; run all gens
        for function in callable_functions.values():
            function(save_prefix)
    else:
        if not sys.argv[1] in callable_functions:
            raise ValueError('Command line option must be the name of '+
                'a callable function') from None
        callable_functions[sys.argv[1]](save_prefix, *sys.argv[2:])

if __name__ == '__main__':
    main()
