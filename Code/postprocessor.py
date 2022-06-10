#!/usr/bin/env python3
# postproccesor.py

# Note: this package requires xrscipy
# This package is not packaged by pypi and must be installed from
# source:
#   git clone https://github.com/fujiisoup/xr-scipy
#   cd xr-scipy
#   python setup.py install
import sys
import shutil
import glob
import scipy as sp
import scipy.integrate
import scipy.signal
import numpy as np
import scipy.special as spec
import xarray as xr
import data_csv
from inspect import signature
from useful_functions import round_sig_figs, derivative, \
        spatial_xarray_derivative, get_var_stats,\
        find_peak_indices, find_peak_coords, interpolated_peak_coords,\
        find_inflection_heights, depth, find_other_dimension, \
        calculate_froude, calculate_water_velocity

def skewness(profile, var='t*sqrt(g/h)', periodic=False):
    """Get the skewness of the solution calculated with
    solve_system.

    Returns
    -------
    skewness : ndarray(t.size,)
        Returns the skewness calculated at each time step.
    """

    t = profile[var]
    tLen,_,_ = get_var_stats(profile, var=var, periodic=periodic)

    average_sol_cubed = (profile**3).integrate(coord=var)/(tLen)
    average_sol_squared = (profile**2).integrate(coord=var)/(tLen)

    skewness = average_sol_cubed/average_sol_squared**(3/2)

    return skewness

def asymmetry(profile, asym_half=None, var='t*sqrt(g/h)',
        periodic=False):
    """Get the asymmetry of the solution calculated with
    solve_system.

    Returns
    -------
    asymmetry : ndarray(t.size,)
        Returns the asymmetry calculated at each time step.
    """

    t = profile[var]
    tLen,_,_ = get_var_stats(profile, var=var, periodic=periodic)

    # Calculate the hilbert transform
    # Confusingly, sp.signal.hilbert gives the analytic signal, x -> x + i*H(x)
    # so take the imaginary part
    var_index = profile.dims.index(var)
    profile_hilbert = profile.copy(data=
            np.imag(sp.signal.hilbert(profile,axis=var_index)))

    average_hilbert_cubed = (profile_hilbert**3).integrate(coord=var)/(tLen)
    average_sol_squared = (profile**2).integrate(coord=var)/(tLen)

    asymmetry = average_hilbert_cubed/average_sol_squared**(3/2)

    return asymmetry

def maximum(profile, var='t*sqrt(g/h)'):
    """Get the height of the function at each time step.

    Returns
    -------
    height : ndarray(t.size,)
        Returns the maximum calculated at each time step.
    """

    maximum = profile.max(dim=var)

    return maximum

def energy(profile, var='t*sqrt(g/h)', periodic=False):
    t = profile[var]
    tLen,_,_ = get_var_stats(profile, var=var, periodic=periodic)

    # Calculate energy
    # Convert from eta'^2 = eta^2/h^2 to energy density (energy per unit
    # length) dE' = d(E/rho_w/g/h^2) = rho_w*g*eta^2*dx/rho_w/g/h^2 =
    # (eta/h)^2*dx = (eta')^2*dx
    # (Primes denote the nondim variables used throughout this solver)
    # energy_density = profile**2*dx

    # Convert from energy density dE' = d(E/h^2/rho_w/g) to energy
    # E' = E/rho_w/g/h^2 = int dE' = int (eta')^2*dx
    # Note: this is the total energy contained in the domain; ie, if
    # there are n wavelengths, this is n*(energy per wavelength)
    energy = (profile**2).integrate(coord=var)/(tLen)

    return energy

def peak_speed(profile, var='t*sqrt(g/h)', periodic=False):

    # Find location of peaks
    peak_times = interpolated_peak_coords(profile, num_peaks=1,
            dim_to_search=var, periodic=periodic)

    other_dim = find_other_dimension(profile, var)

    with np.errstate(divide='ignore',invalid='ignore'):
        # Calculate speed
        peak_speed = np.gradient(profile[other_dim])/np.gradient(peak_times)

        # interpolated_peak_coords returns -np.inf for any peak not found (ie, if only 2
        # peaks are found but num_peaks=3, the last peak index will be -1)
        # Return -np.inf for the speed at any of these corresponding
        # times
        peak_speed[peak_times == -np.inf] = -np.inf

    return peak_speed

def full_width_half_maximum(profile, var='t*sqrt(g/h)', periodic=False):

    maximum = profile.max(dim=var)
    maximum_coord = interpolated_peak_coords(profile, num_peaks=1,
            dim_to_search=var, periodic=periodic)

    half_max = maximum/2

    profile_less_half_max = -np.abs(profile - half_max)

    # Find the coordinates where the profile is at half_max
    half_max_coords = interpolated_peak_coords(profile_less_half_max,
            dim_to_search=var, periodic=periodic)

    if periodic:
        # Wrap any points in the right-half of the domain to negative
        # values
        left_edge = profile[var].min()
        xLen,_,_ = get_var_stats(profile, var=var, periodic=periodic)
        midpoint = left_edge + xLen/2

        half_max_coords = xr.where(half_max_coords > midpoint,
                half_max_coords - xLen, half_max_coords)

    # Find the half_max_coord closest to maximum_coord, but on its left
    # (in case there are additional half_max locations further away)
    half_max_coord_left = half_max_coords.where(
            half_max_coords < maximum_coord).max(
                    dim='peak_mag_high_to_low')
    # Find the half_max_coord closest to maximum_coord, but on its right
    # (in case there are additional half_max locations further away)
    half_max_coord_right = half_max_coords.where(
            half_max_coords > maximum_coord).min(
                    dim='peak_mag_high_to_low')

    # Calculate the full-width at half-maximum
    full_width_half_maximum = half_max_coord_right - half_max_coord_left

    # Filter with a 4th-order Butterworth, low-pass filter with critical
    # frequency at 1/8th of the Nyquist frequency
    sos = sp.signal.butter(4, 0.125, output='sos')
    full_width_half_maximum = sp.signal.sosfiltfilt(sos,
            full_width_half_maximum)

    return full_width_half_maximum

def trim_pre_breaking(profile, var='t*sqrt(g/h)', periodic=None,
        breaking_froude=1/3):

    if breaking_froude is None:
        return profile

    if periodic is None:
        periodic=profile.attrs.get('periodic',True)

    other_var = find_other_dimension(profile, var)

    breaking_time = breaking_froude_time(profile,
            breaking_froude=breaking_froude, var=other_var,
            periodic=periodic)

    profile.attrs['breaking_froude'] = breaking_froude

    if np.isnan(breaking_time):
        # breaking_froude was not reached
        profile.attrs['prebreaking'] = False
        return profile
    else:
        trimmed_profile = profile.where(profile[var] <=
                breaking_time, drop=True)
        trimmed_profile.attrs['prebreaking'] = True

        return trimmed_profile

def breaking_froude_time(profile, breaking_froude=None, var='x/h',
        periodic=True):

    froude_nums = froude_number(profile, var=var, periodic=periodic)

    max_froude_over_space = froude_nums.max(dim=var)

    # Check if breaking_froude is ever reached
    if (max_froude_over_space < breaking_froude).all():
        return np.nan
    else:
        # argmax will stop at the first True, corresponding to the first
        # break time
        breaking_time = (max_froude_over_space >= breaking_froude).idxmax()

    return breaking_time

def froude_number(profile, var='x/h', periodic=True, **kwargs):
    _,_,dx = get_var_stats(profile, var=var, periodic=periodic)
    if periodic:
        deriv_type = 'periodic_fd'
    else:
        deriv_type = 'gradient'

    def calculate_froude_shim(profile, x, **kwargs):
        # apply_ufunc inflates a 1D array into a 2D array, but
        # calculate_froude expects a 1D array, so squeeze it first
        x = np.squeeze(x)
        froude = calculate_froude(profile, x, **kwargs)
        return froude

    # Calculate the froude numbers at each location and time
    # Note: froude_number takes values normalized in the manner of the
    # manuscript: eta'=eta/h/eps and x'=x/L_0, so we need to rescale the
    # current variables eta'=eta/h to eta'/eps=eta/h/eps and x'=x/h to
    # x'/sqrt(mu)=x/h/(h/L_0)=x/L_0
    # (Primes denote the nondim variables used throughout this solver)
    froude_nums = xr.apply_ufunc(calculate_froude_shim,
            profile/profile.attrs['eps'],
            profile[var]*np.sqrt(profile.attrs['mu']),
            input_core_dims=[[var],[var]],
            output_core_dims=[[var]],
            kwargs={'deriv_type' : deriv_type,
                **profile.attrs,
                'slope' : profile.attrs['slope'],
                'dx' : dx*np.sqrt(profile.attrs['mu']),
                **kwargs},
            vectorize=True
            )

    return froude_nums

def water_velocities(profile, var='x/h', periodic=True):
    def calculate_water_velocity_shim(profile, x, **kwargs):
        # apply_ufunc inflates a 1D array into a 2D array, but
        # calculate_water_velocity expects a 1D array, so squeeze it first
        x = np.squeeze(x)
        froude = calculate_water_velocity(profile, x, **kwargs)
        return froude

    _,_,dx = get_var_stats(profile, var=var, periodic=periodic)
    if periodic:
        deriv_type = 'periodic_fd'
    else:
        deriv_type = 'gradient'

    # Calculate the water velocity at each location and time
    # Note: calculate_water_velocity takes values normalized in the
    # manner of the manuscript: eta'=eta/h/eps and x'=x/L_0, so we need
    # to rescale the current variables eta'=eta/h to eta'/eps=eta/h/eps
    # and x'=x/h to x'/sqrt(mu)=x/h/(h/L_0)=x/L_0
    # (Primes denote the nondim variables used throughout this solver)
    water_velocities = xr.apply_ufunc(calculate_water_velocity_shim,
            profile/profile.attrs['eps'],
            profile[var]*np.sqrt(profile.attrs['mu']),
            input_core_dims=[[var],[var]],
            output_core_dims=[[var]],
            kwargs={'deriv_type' : deriv_type,
                **profile.attrs,
                'slope' : profile.attrs['slope'],
                'dx' : dx*np.sqrt(profile.attrs['mu'])},
            vectorize=True,
            )

    water_velocities.attrs = profile.attrs

    return water_velocities

def spatial_fourier_transform(profile, repeat_times = 5):
    xLen,xNum,dx = get_var_stats(profile,
            periodic=profile.attrs.get('periodic',True))

    # Resample (via interpolation) to get a higher FFT resolution
    profileRepeated = np.tile(profile, (repeat_times,1))

    # Take spatial FFT \hat'{eps*eta'} = \hat{eps*eta'}/L_0 =
    # \hat{eta}/(L_0*h)
    # (Primes denote the nondim variables used throughout this solver)
    # (scale FFT by 1/N so the FFT of a sinusoid has unit amplitude;
    # this also gives it the same units as the continuous Fourier
    # Transform)
    profileFFT = np.fft.fft(profileRepeated,
            axis=0)/xNum/repeat_times

    # Generate spatial FFT conjugate coordinate
    # Convert from numpy's wavenumber in cycles per x-unit to our
    # radians per x-unit by multiplying by 2*pi radians/cycle
    kappa = np.fft.fftfreq(xNum*repeat_times, dx)*2*np.pi
    # Convert from kappa' = kappa*L_0 to
    #  kappa'*sqrt(mu) = kappa*L_0*h/L_0 = kappa*h
    kappa = kappa*np.sqrt(float(profile.attrs['mu']))

    # Shift zero to center
    kappa = np.fft.fftshift(kappa)
    profileFFT = np.fft.fftshift(profileFFT,axes=0)

    # Repackage as a DataArray
    fourier_timeseries = xr.DataArray(profileFFT,
            dims=('kappa*h', 't*sqrt(g/h)'),
            coords={'kappa*h' : kappa, 't*sqrt(g/h)' :
                profile['t*sqrt(g/h)']}, attrs=profile.attrs)

    return fourier_timeseries

def convert_one_on_L_0_to_k(signal):
    # Convert from kappa'*h' = kappa*L_0*h/L_0 = kappa*h to
    # kappa'*h'/sqrt(mu)/k' = kappa*h*L_0/(h)/(k*L_0) = kappa/k
    signal = signal.assign_coords({'kappa/k' :
        signal['kappa*h']/float(signal.attrs['mu'])/\
                (2*np.pi/float(signal.attrs['wave_length']))})

    # Replace kappa*h with kappa/k as dimensional coordinate
    signal = signal.swap_dims({'kappa*h' : 'kappa/k'})

    # Remove kappa/h coordinate
    signal = signal.drop('kappa*h')

    return signal

def power_spectrum(fourier_transformed):
    # Calculate power spectrum (ie abs squared) \abs{\hat'{eps*eta'}}^2 =
    # \abs{\hat{eta}}^2/(L_0^2*h^2)
    # (Primes denote the nondim variables used throughout this solver)
    power_spec = np.absolute(fourier_transformed)**2
    power_spec.attrs = fourier_transformed.attrs

    return power_spec

def temporal_fourier_transform(signal, rel_tol=1e-3):

    tLen, tNum, dt = get_var_stats(signal, var='t*sqrt(g/h)',
            periodic=False)

    # Check if dt is a scalar (evenly spaced) or vector unevenly spaced
    if not np.isscalar(dt):
        max_dt = np.amax(dt)
        new_tNum = int(np.floor(tLen/max_dt))

        t = signal['t*sqrt(g/h)']
        attrs = signal.attrs

        # Resample data
        signal_interp_func = sp.interpolate.interp1d(
                x=t, y=signal)
        t_interp = np.linspace(t[0],t[-1], num=new_tNum)
        signal_interp = signal_interp_func(t_interp)
        signal.attrs = attrs

        coords = dict(signal.coords)
        coords['t*sqrt(g/h)'] = t_interp

        signal = xr.DataArray(signal_interp,
            dims=signal.dims,
            coords=coords,
            attrs=attrs)

        dt = max_dt
        tNum = new_tNum

    # Convert from numpy's wavenumber in cycles per t1-unit to our
    # radians per t-unit by multiplying by 2*pi radians/cycle
    omega = np.fft.fftfreq(tNum, dt)*2*np.pi
    # Convert from omega' = omega*L_0/sqrt(g*h)/eps to
    #  omega'/k' = omega*L_0/sqrt(g*h)/k/L_0 = omega/sqrt(g*h)/k
    omega = omega*float(signal.attrs['wave_length'])/2/np.pi

    # Shift zero to center
    omega = np.fft.fftshift(omega)

    # Make a mesh of unshifted frequencies first for multiplying each
    # mode by exp(sqrt(1+P)*k*t)
    omega_mesh,kappa_mesh = np.meshgrid(omega,signal['kappa/k'])

    # Set kappa-columns with small values equal to zero so we don't blow them up
    tol = np.amax(np.abs(signal))*rel_tol

    less_than_tol = np.abs(signal)<tol

    kappa_always_small = less_than_tol.all(dim='t*sqrt(g/h)')

    signal[{'kappa/k' : kappa_always_small}] = 0

    # Save values we will need for a calculation
    A = signal.attrs.get('A',1)
    B = signal.attrs.get('B',3/2)
    eps = signal.attrs.get('eps', 0.2)
    H0 = signal.attrs.get('H0', 2)
    mu = signal.attrs.get('mu', 3/4*H0*eps)
    C = signal.attrs.get('C', 1/6*mu/eps)
    P = signal.attrs.get('P', 0.1)
    G = signal.attrs.get('G', -1/2*P*np.sqrt(mu/eps))
    m = signal.attrs.get('m', H0*B/3/C)
    E = spec.ellipe(m)
    K = spec.ellipk(m)

    if G != 0:
        # Multiply each mode by (1+t/td) with
        # td = 45/4*A*C/G/B*m/H0*(m^2-m+2*E/K-2*E^2/K^2)/(-m^2+3*m-2+2*(m^2-m+1)*E/K)
        td = 45/4*A*C/G/B*m/H0*(m**2-m+2*E/K-2*E**2/K**2)/\
                (-m**2+3*m-2+2*(m**2-m+1)*E/K)
    else:
        # Explicitly define td to prevent a divide by zero error
        td = np.inf

    signal_modified = (1+signal['t*sqrt(g/h)'].values/td)*signal

    # Take temporal FFT \hat'{\hat'{eps*eta'}} =
    # \hat'{\hat{eps*eta'}}/L_0 = \hat{\hat{eps*eta'}}/L_0^2*sqrt(g*h) =
    # \hat{\hat{eta}}*sqrt(g/h)/L_0^2
    # (Primes denote the nondim variables used throughout this solver)
    # (scale FFT by 1/N so the FFT of a sinusoid has unit amplitude;
    # this also gives it the same units as the continuous Fourier
    # Transform)
    signal_double_fourier = np.fft.fft(signal_modified, axis=1)/tNum

    # Shift zero to center
    signal_double_fourier = np.fft.fftshift(signal_double_fourier,axes=1)

    signal_double_fourier = xr.DataArray(signal_double_fourier,
            dims=('kappa/k', 'omega/sqrt(g*h)/k/eps'),
            coords={'kappa/k' : signal['kappa/k'],
                'omega/sqrt(g*h)/k/eps' : omega}, attrs=signal.attrs)

    return signal_double_fourier

def biphase(profile):
    # Take spatial FFT \hat'{eps*eta'} = \hat{eps*eta'}/L_0 = \hat{eta}/L_0/h
    # (Primes denote the nondim variables used throughout this solver)
    # (scale FFT by 1/N so the FFT of a sinusoid has unit amplitude;
    # this also gives it the same units as the continuous Fourier
    # Transform)
    fourier = temporal_fourier_transform(profile)
    power_spec = power_spectrum(fourier)

    # Only include first 2 peaks
    power_spec_peak_indices = find_initial_peak_indices(power_spec, num_peaks=2)

    # Get indices for primary (m=1) and first harmonic (m=2)
    primaryIndex = power_spec_peak_indices[0]
    firstHarmonicIndex = power_spec_peak_indices[1]

    # Calculate bispectra
    # Note: this is the opposite sign convention to our
    # DeepWaterBiphaseManuscript; however, it matches the standard sign
    # convention, as well as that of Leykin et al 1995 and Feddersen and
    # Veron 2005
    bispectra = fourier[primaryIndex,:]**2*\
            np.conjugate(fourier[firstHarmonicIndex])

    # Calculate biphase
    biphase = np.angle(bispectra)

    return biphase

def bicoherence(profile):
    # Note: this function is not useful for deterministic outputs (like
    # ours) since the bicoherence is identically unity

    # Take spatial FFT \hat'{eps*eta'} = \hat{eps*eta'}/L_0 =
    # \hat{eta}/(L_0*h)
    # (Primes denote the nondim variables used throughout this solver)
    # (scale FFT by 1/N so the FFT of a sinusoid has unit amplitude;
    # this also gives it the same units as the continuous Fourier
    # Transform)
    fourier = spatial_fourier_transform(profile)

    fourier = convert_one_on_L_0_to_k(fourier)

    wrap_upper = fourier['kappa/k'].max()
    wrap_lower = fourier['kappa/k'].min()
    wrap_to_kappa = lambda x : (x - wrap_lower) % (wrap_upper -
            wrap_lower)+wrap_lower

    bispectra = xr.DataArray(None, dims=('kappa1/k','kappa2/k'),
        coords={'kappa1/k':fourier['kappa/k'].values,
        'kappa2/k':fourier['kappa/k'].values})
    bicoherence = bispectra

    # Calculate bispectra
    bispectra_eq =  lambda kappa1, kappa2 : fourier.loc[{'kappa/k' : kappa1}]*\
            fourier.loc[{'kappa/k' : kappa2}]*\
            np.conjugate(fourier.sel({'kappa/k' :
                wrap_to_kappa(kappa1+kappa2)}, method='nearest'))
    bispectra = bispectra_eq(bispectra['kappa1/k'],
            bispectra['kappa2/k'])

    # Calculate bicoherence
    bicoherence_eq = lambda kappa1,kappa2 : \
        np.abs(bispectra.sel({'kappa1/k':kappa1, 'kappa2/k':kappa2}))/\
                np.abs(fourier.sel({'kappa/k':kappa1}, method='nearest')*\
                fourier.sel({'kappa/k':kappa2}, method='nearest'))/\
                np.abs(fourier.sel({'kappa/k':wrap_to_kappa(kappa1+kappa2)},
                    method='nearest'))
    bicoherence = bicoherence_eq(bicoherence['kappa1/k'],\
            bicoherence['kappa2/k'])

    bicoherence.attrs = profile.attrs
    bicoherence.name = 'bicoherence'

    # Remove extraneous dimension
    bicoherence = bicoherence.reset_coords(names='kappa/k', drop=True)

    return bicoherence

def find_initial_peak_indices(signal, **kwargs):

    signal_initial = signal[{'t*sqrt(g/h)':0}].reset_coords(
            't*sqrt(g/h)', drop=True)

    # Determine the name of the coordinate (there should be only one
    # since we removed the time coordinate)
    coordinate = list(signal_initial.coords.keys())

    if len(coordinate) > 1:
        raise(ValueError("Too many dimensions when trying to find"+\
        "initial peak; there should only be the 't*sqrt(g/h)"+\
        "dimension and one additional dimension"))
    else:
        coordinate = coordinate[0]

    # Find coordinates of peaks
    signal_peak_indices = find_peak_indices(signal_initial,
            dim_to_search=coordinate, **kwargs)

    return signal_peak_indices

def truncate_after_peak(signal, num_peaks=3):
    signal_initial = np.abs(signal[{'t*sqrt(g/h)':0}])

    # Only include first num_peaks+1 (we need one extra since the
    # right-sided base always gives the right window limit, so we'll use
    # the n+1th left base limit to define the nth right base limit)
    signal_peak_indices = find_initial_peak_indices(np.abs(signal), num_peaks=num_peaks+1)

    # Find peak bases in initial data (peaks shouldn't move over time either)
    signal_left_base_indices = sp.signal.peak_prominences(
            signal_initial, signal_peak_indices)[1]

    # Use the n+1th left base limit to define the nth right base limit
    signal_right_base_indices = signal_left_base_indices[1:]
    signal_left_base_indices= signal_left_base_indices[:-1]

    # Take the last base indices
    last_base_index = signal_right_base_indices[-1]

    # Calculate the last base value
    last_base = signal_initial['kappa/k'][last_base_index].item()

    # Cut off after the last base (add 1 since we want the last base
    # *inclusive)
    signal = signal.sel({'kappa/k' : slice(0, last_base)})

    return signal

def annotate_peak_locations(signal, mode_num=1):
    signal_initial = np.abs(signal[{'ts*sqrt(g/h)':0}])

    # Only include first num_peaks
    signal_peak_indices = find_initial_peak_indices(np.abs(signal), num_peaks=mode_num)

    # Store height (specifically, the largest height as a function of
    # time) and bases of second peak for inset image
    signal_peak_height = np.amax(signal[
        {'kappa/k':signal_peak_indices[mode_num-1]}]).item()

    # Find bases of mode_num-th peak in initial data (peaks shouldn't
    # move over time either) Calculate using 0.9999 prominence since we
    # want it cropped closely to the peak; the truncate_after_peak base
    # finding prescription would go from the left side of mode_num-th
    # peak to the left side of mode_num+1-th peak, including all the
    # intervening flat space.
    signal_peak_base_indices = sp.signal.peak_widths(
            signal_initial, [signal_peak_indices[mode_num-1]],
            rel_height=0.9999)[2:]

    # Convert from indices to kappa values by multiplying by the
    # kappa[1] (since all steps are evenly spaced)
    _,_,dkappa = get_var_stats(signal_initial, var='kappa/k',
            periodic=False)
    signal_peak_base = np.array(signal_peak_base_indices).flatten()*round(dkappa,2)

    # Cut off after the last base (add 1 since we want the last base
    # *inclusive)
    peak_info = {
            str(mode_num)+'-mode_left_base' : signal_peak_base[0],
            str(mode_num)+'-mode_right_base' : signal_peak_base[1],
            str(mode_num)+'-mode_height' : signal_peak_height,
            }

    return peak_info

def time_fractions(signal,fractions=[0,1/2,1]):
    # Trim snapshots
    snapshot_fracs = np.array(fractions)

    tLen = float(signal['t*sqrt(g/h)'][-1])
    tNum = signal['t*sqrt(g/h)'].size

    # Convert snapshot fractions to snapshot times
    snapshot_ts = snapshot_fracs*tLen

    # Find nearest match
    signal = signal.sel({'t*sqrt(g/h)':snapshot_ts},
            method='nearest')

    return signal

def trim_time(signal):

    slope = signal.attrs.get('slope',
            signature(depth).parameters['slope'].default)

    if slope != 0:
        # Determine signal half-width L_0/h_0 (in terms of Knowles and
        # Yeh's L_0 parameter)
        half_width = 1/np.sqrt(float(signal.attrs['mu']))

        # Calculate offshore beach break and onshore beach break
        min_depth = signal.attrs.get('min_depth',
                signature(depth).parameters['min_depth'].default)
        shelf_break = signal.attrs.get('shelf_break',
                signature(depth).parameters['shelf_break'].default)
        if slope != 0:
            top_of_slope = (1-min_depth)/slope + shelf_break
        else:
            top_of_slope = np.inf

        # Calculate peak times
        peak_times = find_peak_coords(signal, num_peaks=1)

        # Get time when wave is a half_width away from shelf_break
        shelf_break_time = peak_times.sel({'x/h':shelf_break-half_width},
            method='nearest')

        # Get time when wave is a half_width away from shelf_break
        top_of_slope_time = peak_times.sel({'x/h':top_of_slope-half_width},
            method='nearest')

        # Check that the peak actually reaches the slope (otherwise,
        # top_of_slope_time will simply be the "peak" observed at the top of
        # the slope, arising from either noise or the front of the wave)
        final_peak_location = find_peak_coords(signal[{'t*sqrt(g/h)':-1}],
                dim_to_search='x/h', num_peaks=1)
        if final_peak_location < top_of_slope:
            final_peak_time = signal['t*sqrt(g/h)'][-1]
        else:
            final_peak_time = top_of_slope_time

        mid_time = (shelf_break_time + final_peak_time)/2

        snapshot_ts = [shelf_break_time, mid_time, final_peak_time]

        # Find nearest match
        signal = signal.sel({'t*sqrt(g/h)':snapshot_ts},
                method='nearest')

        return signal
    else:
        return time_fractions(signal)

def trim_space(signal):
    # Trim extent
    leftLimit = -55
    rightLimit = 55

    # Trim snapshots
    signal = signal.where(np.logical_and(signal['x/h']>leftLimit,
        signal['x/h']<rightLimit),drop=True)

    return signal

def time_downsample(signal, downsample_factor=1, keep_last=True):

    from scipy.signal import sosfiltfilt

    def decimate_signal(signal, q, dim):
        order = 4
        new_f_nyq = 1.0 / q
        f_crit_norm = np.asarray(new_f_nyq, dtype=float)
        sos = scipy.signal.iirfilter(order, f_crit_norm,
                output='sos',btype='lowpass')
        ret = xr.apply_ufunc(sosfiltfilt, sos, signal,
                                 input_core_dims = [[],[dim]],
                                 output_core_dims = [[dim]])

        ret = ret.isel(**{dim: slice(None, None, q)})
        return ret

    dim = 't*sqrt(g/h)'

    # Down sample the time component to save space since we don't need
    # the higher frequencies
    signal_downsampled = decimate_signal(signal, downsample_factor, dim=dim)

    # Copy over attributes
    signal_downsampled.attrs = signal.attrs

    return signal_downsampled

def generate_statistics(filename=None, data_array=None,
        asymmetry_partitions=None, save_inflection_heights=True,
        trim_statistics=True, primary_var=None,
        integration_var='t*sqrt(g/h)', periodic_primary_var=None,
        periodic_integration_var=False):

    if filename is not None:
        # Extract data
        data_array = data_csv.load_data(filename)
    elif data_array is None:
        raise(ValueError('Must pass either filename or data_array to generate_statistics'))

    if primary_var is None:
        primary_var = 'x/h'
        if periodic_primary_var is None:
            periodic_primary_var = data_array.attrs.get('periodic',
                    True)

    # Trim to pre-breaking
    data_array = trim_pre_breaking(data_array,
            periodic=periodic_primary_var)

    # Calculate max height
    maximums = maximum(data_array, var=integration_var)

    # Calculate skewness
    skewnesses = skewness(data_array, var=integration_var,
            periodic=periodic_integration_var)

    # Calculate asymmetry
    asymmetries = asymmetry(data_array, var=integration_var,
            periodic=periodic_integration_var)
    if asymmetry_partitions:
        asymmetries_left = asymmetry(data_array, asym_half='left',
                var=integration_var, periodic=periodic_integration_var)
        asymmetries_right = asymmetry(data_array, asym_half='right',
                var=integration_var, periodic=periodic_integration_var)

    save_biphase = data_array.attrs.get('wave_type',None) == 'cnoidal'
    if save_biphase:
        # Calculate biphase
        biphases = biphase(data_array, var=integration_var,
                periodic=periodic_integration_var)

    # Calculate energy
    energies = energy(data_array, var=integration_var,
            periodic=periodic_integration_var)

    # Calculate peak times
    peak_times = interpolated_peak_coords(data_array, num_peaks=1,
            dim_to_search=integration_var,
            periodic=periodic_integration_var)

    # Calculate speed of the peak
    peak_speeds = peak_speed(data_array, var=integration_var,
            periodic=periodic_integration_var)

    if save_inflection_heights:
        # Determine inflection heights
        inflection_heights = find_inflection_heights(data_array,
                dim_to_search=primary_var, periodic=periodic_primary_var)

    # Determine full-width at half maximum t_fwhm*sqrt(g/h)
    fwhm_time = full_width_half_maximum(data_array, var=integration_var,
            periodic=periodic_integration_var)

    # Combine shape statistics
    statistics = xr.Dataset(data_vars = {
        'max(eta)/h' : (primary_var , maximums.data),
        'skewness' : (primary_var , skewnesses.data),
        'asymmetry' : (primary_var , asymmetries.data),
        **({'asymmetry_left' : (primary_var ,asymmetries_left.data),
            'asymmetry_right' : (primary_var ,asymmetries_right.data),
            } if asymmetry_partitions else {}),
        **({'biphase' : (primary_var , biphases.data)} if
            save_biphase else {}),
        'E/E_0' : (primary_var , energies.data),
        't_peak*sqrt(g/h)' : (primary_var , peak_times.data),
        'c_peak/sqrt(g*h)' : (primary_var , peak_speeds.data),
        **({'z_inflection/h' : (primary_var , inflection_heights.data)} if
            save_inflection_heights else {}),
        't_fwhm*sqrt(g/h)' : (primary_var , fwhm_time.data),
        },
        coords = {primary_var :
            data_array[primary_var]},
        attrs=data_array.attrs)

    slope = data_array.attrs.get('slope',
            signature(depth).parameters['slope'].default)

    if trim_statistics and slope != 0:
        # Only consider signal between the starting peak and the ending peak
        # (or top of slope, whichever happens first)
        initial_peak = find_peak_coords(data_array[{integration_var:0}],
                dim_to_search=primary_var, num_peaks=1)
        final_peak = find_peak_coords(data_array[{integration_var:-1}],
                dim_to_search=primary_var, num_peaks=1)

        if periodic_primary_var:
            # If initial_peak is in right-half of domain, wrap back to
            # negative coordinates before the left-half of the domain
            left_edge = data_array[primary_var].min()
            xLen,_,_ = get_var_stats(data_array, var=primary_var,
                    periodic=periodic_primary_var)
            midpoint = left_edge + xLen/2
            if initial_peak > midpoint:
                initial_peak = initial_peak - xLen

            # If final_peak is before initial_peak, it has likely wrapped
            # around the domain
            if final_peak < initial_peak:
                final_peak = final_peak + xLen

        min_depth = data_array.attrs.get('min_depth',
                signature(depth).parameters['min_depth'].default)
        shelf_break = data_array.attrs.get('shelf_break',
                signature(depth).parameters['shelf_break'].default)
        top_of_slope = (1-min_depth)/slope + shelf_break

        final_peak = np.minimum(final_peak, top_of_slope)

        statistics = statistics.where(np.logical_and(
            data_array[primary_var] >= initial_peak,
            data_array[primary_var] <= final_peak), drop=True)

    return statistics

def process_shape_statistics(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Snapshots'

    # Find filenames
    filenames = data_csv.find_filenames(load_prefix, filename_base,
            allow_multiple_files=True)

    for filename in filenames:
        # Create shape statistics
        statistics = generate_statistics(filename)

        # Save statistics
        data_csv.save_data(statistics, save_prefix+'Shape-Statistics',
                **statistics.attrs)

def process_shape_statistics_peak_location(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Snapshots'

    # Find filenames
    filenames = data_csv.find_filenames(load_prefix, filename_base,
            allow_multiple_files=True)

    for filename in filenames:
        # Create shape statistics
        statistics = generate_statistics(filename,
                primary_var='t*sqrt(g/h)', integration_var='x/h',
                periodic_primary_var=False,
                periodic_integration_var=True,
                save_inflection_heights=False, trim_statistics=False)

        # Fix name of variable
        statistics = statistics.rename({'t_peak*sqrt(g/h)' : 'x_peak/h'})
        statistics = statistics.rename({'t_fwhm*sqrt(g/h)' : 'x_fwhm/h'})

        # Change independent variable from t*sqrt(g/h) to x_peak/h
        statistics = statistics.set_coords('x_peak/h')
        statistics = statistics.swap_dims({'t*sqrt(g/h)':'x_peak/h'})
        statistics = statistics.drop_vars('t*sqrt(g/h)')

        # Save statistics
        data_csv.save_data(statistics,
                save_prefix+'Shape-Statistic-Peak-Locations',
                **statistics.attrs)

def process_power_spec_vs_kappa(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Snapshots'

    # Find filenames
    filenames = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type':'cnoidal'},
            allow_multiple_files=True)

    for filename in filenames:
        # Extract data
        data_array = data_csv.load_data(filename)

        # Trim to pre-breaking
        data_array = trim_pre_breaking(data_array)

        # Trim times
        power_spec = trim_time(power_spec)

        # Calculate power spectrum
        power_spec = power_spectrum(spatial_fourier_transform(
            data_array))

        # Convert from kappa*h to kappa/k coordinate
        power_spec = convert_one_on_L_0_E_to_k(power_spec)

        # Trim to num_peaks modes
        power_spec = truncate_after_peak(power_spec)

        # Get peak information
        peak_info = annotate_peak_locations(power_spec, mode_num=2)

        # Save power spectrum
        data_csv.save_data(power_spec, save_prefix+'Power-Spec-vs-Kappa',
                **data_array.attrs, **peak_info, stack_coords=True)

def process_power_spec_vs_time(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Snapshots'

    # Find filenames
    filenames = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type':'cnoidal'},
            allow_multiple_files=True)

    for filename in filenames:
        # Extract data
        data_array = data_csv.load_data(filename)

        # Trim to pre-breaking
        data_array = trim_pre_breaking(data_array)

        # Calculate power spectrum
        power_spec = power_spectrum(spatial_fourier_transform(
            data_array))

        # Convert from kappa*h to kappa/k coordinate
        power_spec = convert_one_on_L_0_E_to_k(power_spec)

        # Restrict to first num_peaks modes
        power_spec = power_spec[{'kappa/k':
            find_initial_peak_indices(power_spec, num_peaks=3)}]

        # Normalize by initial time
        power_spec = power_spec/power_spec[{'t*sqrt(g/h)':0}]

        # Transpose to put the dependent data as the row index and for
        # convenience when viewing the CSV file (since there are
        # currently more columns than rows)
        power_spec = power_spec.transpose()

        # Save power spectrum
        data_csv.save_data(power_spec, save_prefix+'Power-Spec-vs-Time',
                **data_array.attrs, stack_coords=True)

def process_wavenumber_frequency(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Snapshots'

    # Find filenames
    filenames = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type':'cnoidal'},
            allow_multiple_files=True)

    for filename in filenames:
        # Extract data
        data_array = data_csv.load_data(filename)

        # Trim to pre-breaking
        data_array = trim_pre_breaking(data_array)

        # Calculate spatial fourier transform
        fourier = spatial_fourier_transform(data_array, repeat_times=20)

        # Convert from kappa*h to kappa/k coordinate
        fourier = convert_one_on_L_0_E_to_k(fourier)

        # Calculate temporal fourier transform
        wavenum_freq = temporal_fourier_transform(fourier)

        # Convert to power spectrum
        wavenum_freq = power_spectrum(wavenum_freq)

        # Save wavenumber-frequency data
        data_csv.save_data(wavenum_freq, save_prefix+'Wavenum-Freq',
                **data_array.attrs, stack_coords=True)

def process_bicoherence(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Snapshots'

    # Find filenames
    filenames = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type':'cnoidal'},
            allow_multiple_files=True)

    for filename in filenames:
        # Extract data
        data_array = data_csv.load_data(filename)

        # Trim to pre-breaking
        data_array = trim_pre_breaking(data_array)

        # Calculate the bicoherence
        bicoh = bicoherence(data_array)

        # Save statistics
        data_csv.save_data(bicoh, save_prefix+'Bicoherence',
                **bicoh.attrs)

def process_depth_varying(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'DepthVarying'

    # Find filenames
    filenames = data_csv.find_filenames(load_prefix, filename_base,
            allow_multiple_files=True)

    statistics_list = []
    h_on_L_0_val_list = []
    for filename in filenames:
        # Create shape statistics
        statistics = generate_statistics(filename)

        # Append statistics to list
        h_on_L_0_val_list.append(np.sqrt(float(statistics.attrs['mu'])))
        statistics_list.append(statistics)

    # Combine statistics Datasets
    statistics_datasets = xr.concat(statistics_list,
            dim=xr.DataArray(h_on_L_0_val_list, name='h/L_0',
                dims='h/L_0'))

    # Interpolate data
    statistics_datasets = statistics_datasets.interpolate_na(
                't*sqrt(g/h)', method='spline')

    # Remove mu and wave_length parameter attributes
    statistics_datasets.attrs.pop('mu',None)
    statistics_datasets.attrs.pop('wave_length',None)

    # Choose final time
    statistics_datasets.attrs['t*sqrt(g/h)'] = \
            statistics_datasets['t*sqrt(g/h)'][-1].item()
    statistics_datasets = statistics_datasets[{'t*sqrt(g/h)':-1}
            ].reset_coords(names='t*sqrt(g/h)', drop=True)

    # Save statistics
    data_csv.save_data(statistics_datasets,
            save_prefix+'Shape-vs-Depth',
            **statistics_datasets.attrs)

def process_press_varying(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'PressVarying'

    for wave_type in ['solitary', 'cnoidal']:
        # Find filenames
        filenames = data_csv.find_filenames(load_prefix, filename_base,
                allow_multiple_files=True,
                parameters={'wave_type' : wave_type})

        statistics_list = []
        P_val_list = []
        for filename in filenames:
            # Create shape statistics
            statistics = generate_statistics(filename)

            # Append statistics to list
            P_val_list.append(float(statistics.attrs['P']))
            statistics_list.append(statistics)

        # Combine statistics Datasets
        statistics_datasets = xr.concat(statistics_list,
                dim=xr.DataArray(P_val_list, name='P', dims='P'))

        # Interpolate data
        statistics_datasets = statistics_datasets.interpolate_na(
                    't*sqrt(g/h)', method='spline')

        # Remove P parameter attribute
        statistics_datasets.attrs.pop('P',None)

        # Sort by P
        statistics_datasets = statistics_datasets.sortby('P')

        # Choose final time
        statistics_datasets.attrs['t*sqrt(g/h)'] = \
                statistics_datasets['t*sqrt(g/h)'][-1].item()
        statistics_datasets = statistics_datasets[{'t*sqrt(g/h)':-1}
                ].reset_coords(names='t*sqrt(g/h)', drop=True)

        # Save statistics
        data_csv.save_data(statistics_datasets,
                save_prefix+'Shape-vs-Press',
                **statistics_datasets.attrs)

def process_xt_offset(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Snapshots'

    # Find filenames
    filenames = data_csv.find_filenames(load_prefix, filename_base,
            allow_multiple_files=True)

    for filename in filenames:
        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        # Trim to pre-breaking
        data_array = trim_pre_breaking(data_array)

        # Down sample time
        num_lines = 20
        downsample_factor = int(round(
                data_array['t*sqrt(g/h)'].size/num_lines))
        data_array = time_downsample(data_array,downsample_factor,
                keep_last=False)

        with xr.set_options(keep_attrs=True):
            # Speed in vertical offset per unit time
            speed = 0.1
            # Offset amplitudes by time
            data_array = data_array +\
                    data_array['t*sqrt(g/h)']*speed

        # Save snapshots
        data_csv.save_data(data_array, save_prefix+'XT-Offset',
                **data_array.attrs, stack_coords=True)

def process_biviscosity_variation(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Biviscosity'

    # Find filenames
    filenames = data_csv.find_filenames(load_prefix, filename_base,
            allow_multiple_files=True)

    for filename in filenames:
        # Create shape statistics
        statistics = generate_statistics(filename)

        # If nu_bi is float-0, replace it with int-0
        nu_bi = statistics.attrs['nu_bi']
        nu_bi = str(0 if nu_bi==0 else round_sig_figs(nu_bi,3))

        # Save statistics
        data_csv.save_data(statistics,
                save_prefix+'Biviscosity_nu_bi'+nu_bi,
                **statistics.attrs)

def process_decaying_no_nu_bi(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Decaying-no-NuBi'

    # Find filenames
    filenames = data_csv.find_filenames(load_prefix, filename_base,
            allow_multiple_files=True)

    for filename in filenames:
        # Create shape statistics
        statistics = generate_statistics(filename)

        # Save statistics
        data_csv.save_data(statistics,
                save_prefix+'Decaying-no-NuBi', **statistics.attrs)

def trim_snapshots(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Snapshots'

    # Find filenames
    filenames = data_csv.find_filenames(load_prefix, filename_base,
            allow_multiple_files=True)

    for filename in filenames:
        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        # Trim to pre-breaking
        data_array = trim_pre_breaking(data_array)

        # Trim times
        data_array = trim_time(data_array)

        # Save snapshots
        data_csv.save_data(data_array, save_prefix+'Snapshots',
                **data_array.attrs, stack_coords=True)

def snapshot_locations(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Snapshots'

    # Get break location for default wave (strongest onshore)
    filename = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type' : 'solitary', **kwargs})

    # Extract data
    data_array = data_csv.load_data(filename, stack_coords=True)

    # Trim to pre-breaking
    data_array = trim_pre_breaking(data_array,breaking_froude=1/2)

    # Determine where on the wave the pre-breaking condition is met;
    # starting at the pre-breaking time, we only need to find the
    # location of the Froude maximum. And since Froude(x) is
    # proportional to u(x), we can just find the maximum of the
    # water velocity
    breaking_time = breaking_froude_time(data_array,
            breaking_froude=1/3,
            var='x/h', periodic=True)
    if not data_array.attrs['prebreaking']:
        # If it's not pre-breaking, we can't calculate when to take
        # snapshots
        error('Wave does not break, cannot use to set break location')

    velocity_array = water_velocities(data_array.sel({'t*sqrt(g/h)':breaking_time})).T
    velocity_array = velocity_array.copy(data=velocity_array*velocity_array.attrs['eps'])
    breaking_location = velocity_array.idxmax(dim='x/h').values

    # Find filenames
    filenames = data_csv.find_filenames(load_prefix, filename_base,
            allow_multiple_files=True)

    for filename in filenames:
        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        # Trim to pre-breaking
        data_array = trim_pre_breaking(data_array,breaking_froude=1/2)

        # Restrict to certain locations
        measurement_locations = breaking_location*np.array([1,0.9,0.8,0.7,0.6,0.5])
        data_array = data_array.sel({'x/h':measurement_locations},method='nearest')

        # Save attributes
        data_array.attrs['x/h'] = breaking_location

        # Save snapshots
        data_csv.save_data(data_array, save_prefix+'Snapshot-Locations',
                **data_array.attrs, stack_coords=True)

def trim_knowles_validation(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Knowles-Validation'

    # Find filenames
    filenames = data_csv.find_filenames(load_prefix, filename_base,
            allow_multiple_files=True)

    for filename in filenames:
        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        # Times to save, in seconds, used by Knowles & Yeh (2018)

        times_div_by_sec = 4.03*np.array([4,5,6,7])

        tLen_my_dim, _, _ = get_var_stats(data_array, var='t*sqrt(g/h)',
                periodic=False)

        g_div_by_m_per_sec_sq = 9.81 # gravity in meters per second
        h0_div_by_m = 1 # initial depth in meters used by Knowles (2018)
        # Convert from t'/sqrt(mu) = t*sqrt(g/h) to
        # seconds
        # t'/sqrt(mu)*sqrt((h/m)/(g*sec^2/m)) = t/sec
        # with m = 1 meter and sec = 1 second
        # (Primes denote the nondim variables used throughout this
        # solver)
        tLen_div_by_sec = tLen_my_dim*np.sqrt(
                h0_div_by_m/g_div_by_m_per_sec_sq)

        fractions = times_div_by_sec/tLen_div_by_sec

        # Trim times
        data_array = time_fractions(data_array, fractions=fractions)

        # Save snapshots
        data_csv.save_data(data_array, save_prefix+'Knowles-Validation',
                **data_array.attrs, stack_coords=True)

def trim_knowles_findiff_validation(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Knowles-Findiff-Validation'

    # Find filenames
    filenames = data_csv.find_filenames(load_prefix, filename_base,
            allow_multiple_files=True)

    for filename in filenames:
        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        # Trim to pre-breaking
        temp_data_array = trim_pre_breaking(data_array)

        # Get pre-breaking times
        temp_data_array = trim_time(temp_data_array)

        # Get Knowles times
        validation_t = np.loadtxt(open(
            "ValidationDataGenerated/KnowlesYehValidationT.csv",
            "rb"), delimiter=",")

        validation = xr.DataArray(None,
                dims=['t/sec'],
                coords={'t/sec':validation_t})

        h0_div_by_m = 1 # initial depth in meters
        a0_div_by_m = 0.1 # initial amplitude in meters
        L0_div_by_m = h0_div_by_m*np.sqrt(4/3*h0_div_by_m/a0_div_by_m) # L0 in meters

        g_div_by_m_per_sec_sq = 9.81 # gravity in meters per second

        validation = validation.assign_coords(
                {'t*sqrt(g/h)':
                    validation['t/sec']*np.sqrt(g_div_by_m_per_sec_sq/h0_div_by_m)})

        validation = validation.swap_dims({'t/sec':'t*sqrt(g/h)'})
        validation = validation.drop_vars(['t/sec'])

        # Match nearest time after
        validation_times = validation['t*sqrt(g/h)'].sel(
                {'t*sqrt(g/h)':temp_data_array['t*sqrt(g/h)']},
                method='backfill')

        # Trim times
        tLen, _, _ = get_var_stats(data_array, var='t*sqrt(g/h)',
                periodic=False)
        fractions = validation_times/tLen
        data_array = time_fractions(data_array, fractions=fractions)

        # Save snapshots
        data_csv.save_data(data_array, save_prefix+'Knowles-Findiff-Validation',
                **data_array.attrs, stack_coords=True)

def trim_convergence_validation(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Convergence-Validation'

    # Find filenames
    filenames = data_csv.find_filenames(load_prefix, filename_base,
            allow_multiple_files=True)

    # Find filenames
    filenames = data_csv.find_filenames(load_prefix, filename_base,
            allow_multiple_files=True)

    import os
    for filename in filenames:
        # Extract data
        filename_base = os.path.basename(filename).split('_')[0]

        data_array = data_csv.load_data(filename, stack_coords=True)

        # Try to find the corresponding snapshot
        try:
            snapshot_filename = data_csv.find_filenames(load_prefix,
                    'Snapshots', parameters=data_array.attrs)
        except:
            # There were no snapshot filenames
            # Skip this convergence result
            continue
        else:
            # There was a snapshot filenames

            # Extract data
            snapshot_array = data_csv.load_data(snapshot_filename, stack_coords=True)

        # Trim to pre-breaking
        snapshot_array = trim_pre_breaking(snapshot_array)

        # Trim times
        snapshot_array = trim_time(snapshot_array)

        # Use the same times for convergence
        try:
            data_array = data_array.sel({'t*sqrt(g/h)':snapshot_array['t*sqrt(g/h)']})
        except:
            import warnings
            warnings.warn('Snapshots and convergence t-grids are not aligned')
            # Interpolate instead
            data_array = data_array.interp_like(snapshot_array)

        data_array.attrs['prebreaking'] = snapshot_array.attrs['prebreaking']

        # Save convergence array
        data_csv.save_data(data_array, save_prefix+filename_base,
                **data_array.attrs, stack_coords=True)

        # Calculate Froude number
        froude_numbers = froude_number(data_array).T
        froude_numbers = froude_numbers.copy(data=froude_numbers*data_array.attrs['eps'])
        froude_numbers.attrs = data_array.attrs

        # Save convergence array
        data_csv.save_data(froude_numbers, save_prefix+\
                filename_base.replace('Validation','Water-Velocities'),
                **froude_numbers.attrs, stack_coords=True)

    # Do the same for snapshots for convience
    filename_base = 'Snapshots'

    # Find filenames
    filenames = data_csv.find_filenames(load_prefix, filename_base,
            allow_multiple_files=True)

    # Find filenames
    filenames = data_csv.find_filenames(load_prefix, filename_base,
            allow_multiple_files=True)

    for filename in filenames:

        snapshot_array = data_csv.load_data(filename, stack_coords=True)

        # Trim to pre-breaking
        snapshot_array = trim_pre_breaking(snapshot_array)

        # Trim times
        snapshot_array = trim_time(snapshot_array)

        # Save snapshot array for convenience
        data_csv.save_data(snapshot_array, save_prefix+'Convergence-Validation-Nominal',
                **snapshot_array.attrs, stack_coords=True)

        # Calculate Froude number
        froude_numbers = froude_number(snapshot_array).T
        froude_numbers = froude_numbers.copy(data=froude_numbers*snapshot_array.attrs['eps'])
        froude_numbers.attrs = snapshot_array.attrs

        # Save snapshot array for convenience
        data_csv.save_data(froude_numbers,
                save_prefix+'Convergence-Water-Velocities-Nominal',
                **froude_numbers.attrs, stack_coords=True)

def trim_flat_bottom_comoving_validation(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Flat-Bottom-Comoving-Validation'

    # Find filenames
    filenames = data_csv.find_filenames(load_prefix, filename_base,
            allow_multiple_files=True)

    for filename in filenames:
        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        # Trim to pre-breaking
        data_array = trim_pre_breaking(data_array)

        # Trim times
        data_array = trim_time(data_array)

        # Save snapshots
        data_csv.save_data(data_array, save_prefix+'Flat-Bottom-Comoving-Validation',
                **data_array.attrs, stack_coords=True)

def trim_flat_bottom_knowles_validation(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Flat-Bottom-Knowles-Validation'

    # Find filenames
    filenames = data_csv.find_filenames(load_prefix, filename_base,
            allow_multiple_files=True)

    for filename in filenames:
        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        # Times to save, in seconds, used by Knowles & Yeh (2018)

        times_div_by_sec = 4.03*np.arange(start=1,stop=8)

        tLen_my_dim, _, _ = get_var_stats(data_array, var='t*sqrt(g/h)',
                periodic=False)

        g_div_by_m_per_sec_sq = 9.81 # gravity in meters per second
        h0_div_by_m = 1 # initial depth in meters used by Knowles (2018)
        # Convert from t'/sqrt(mu) = t*sqrt(g/h) to
        # seconds
        # t'/sqrt(mu)*sqrt((h/m)/(g*sec^2/m)) = t/sec
        # with m = 1 meter and sec = 1 second
        # (Primes denote the nondim variables used throughout this
        # solver)
        tLen_div_by_sec = tLen_my_dim*np.sqrt(
                h0_div_by_m/g_div_by_m_per_sec_sq)

        fractions = times_div_by_sec/tLen_div_by_sec

        # Trim times
        data_array = time_fractions(data_array, fractions=fractions)

        # Save snapshots
        data_csv.save_data(data_array, save_prefix+'Flat-Bottom-Knowles-Validation',
                **data_array.attrs, stack_coords=True)

def trim_flat_bottom_forced_validation(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Flat-Bottom-Forced-Validation'

    # Find filenames
    filenames = data_csv.find_filenames(load_prefix, filename_base,
            allow_multiple_files=True)

    for filename in filenames:
        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        # Trim to pre-breaking
        data_array = trim_pre_breaking(data_array)

        # Trim times
        data_array = trim_time(data_array)

        # Save snapshots
        data_csv.save_data(data_array, save_prefix+'Flat-Bottom-Forced-Validation',
                **data_array.attrs, stack_coords=True)

def trim_flat_bottom_boundary_validation(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Flat-Bottom-Boundary-Validation'

    # Find filenames
    filenames = data_csv.find_filenames(load_prefix, filename_base,
            allow_multiple_files=True)

    for filename in filenames:
        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        # Trim to pre-breaking
        data_array = trim_pre_breaking(data_array)

        # Trim times
        data_array = trim_time(data_array)

        # Save snapshots
        data_csv.save_data(data_array, save_prefix+'Flat-Bottom-Boundary-Validation',
                **data_array.attrs, stack_coords=True)

def process_shape_statistics_flat_bottom_forced_validation(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Flat-Bottom-Forced-Validation'

    # Find filenames
    filenames = data_csv.find_filenames(load_prefix, filename_base,
            allow_multiple_files=True)

    for filename in filenames:
        # Create shape statistics
        statistics = generate_statistics(filename,
                primary_var='t*sqrt(g/h)',
                integration_var='x/h',
                periodic_primary_var=False,
                periodic_integration_var=True,
                save_inflection_heights=False)

        # Save statistics
        data_csv.save_data(statistics, save_prefix+'Flat-Bottom-Forced-Shape-Statistics',
                **statistics.attrs)

def process_greens_law_validation(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Greens-Law-Validation'

    # Find filenames
    filename = data_csv.find_filenames(load_prefix, filename_base)

    # Create shape statistics
    statistics = generate_statistics(filename)

    # Save statistics
    data_csv.save_data(statistics, save_prefix+'Greens-Law-Validation',
            **statistics.attrs)

def process_shoaling_rate_validation(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Shoaling-Rate-Validation'

    # Find filenames
    filenames = data_csv.find_filenames(load_prefix, filename_base,
            allow_multiple_files=True)

    for filename in filenames:
        # Create shape statistics
        statistics = generate_statistics(filename)

        # Remove points after mirror_domain_boundary, if it exists
        if statistics.attrs.get('mirror_domain_boundary', None) is not \
                None:
                    statistics = statistics.where(statistics['x/h'] < \
                            statistics.attrs['mirror_domain_boundary'],
                            drop=True)

        # Make local depth an independent variable
        depths = xr.apply_ufunc(depth,
                        statistics['x/h']*np.sqrt(statistics.attrs['mu']),
                        kwargs={'slope' : statistics.attrs['slope'],
                        'mu' : statistics.attrs['mu'],
                        'mirror_domain_boundary' :
                            statistics.attrs.get('mirror_domain_boundary', None),
                        **({'shelf_break' :
                            statistics.attrs.get('shelf_break',
                                None)} if
                            statistics.attrs.get('shelf_break',
                                None) is not None else {}),
                        **({'slope_break_param' :
                            statistics.attrs.get('slope_break_param',
                                None)} if
                            statistics.attrs.get('slope_break_param',
                                None) is not None else {}),
                        **({'min_depth' :
                            statistics.attrs.get('min_depth', None)} if
                            statistics.attrs.get('min_depth', None) is
                            not None else {}),
                        })
        statistics = statistics.assign_coords({'depth/h' : depths})
        statistics = statistics.swap_dims({'x/h' : 'depth/h'})
        statistics = statistics.drop('x/h')

        # Remove duplicates (from the flat bottoms)
        _, index = np.unique(statistics['depth/h'], return_index=True)
        statistics = statistics[{'depth/h':index}]

        # Save statistics
        data_csv.save_data(statistics, save_prefix+'Shoaling-Rate-Validation',
                **statistics.attrs)

def move_terms(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Terms'
    # Simply move the terms data from the load directory to the
    # save directory unchanged

    # Find filenames
    old_filenames = glob.glob(load_prefix+'*'+'Terms'+'*')

    # Rename files
    new_filenames = [filename.replace(load_prefix, save_prefix) for
        filename in old_filenames]

    for old_filename,new_filename in zip(old_filenames, new_filenames):
        # Copy files
        shutil.copy(old_filename, new_filename)

def move_metrics(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Metrics'
    # Simply move the terms data from the load directory to the
    # save directory unchanged

    # Find filenames
    old_filenames = glob.glob(load_prefix+'*'+'Metrics'+'*')

    # Rename files
    new_filenames = [filename.replace(load_prefix, save_prefix) for
        filename in old_filenames]

    for old_filename,new_filename in zip(old_filenames, new_filenames):
        # Copy files
        shutil.copy(old_filename, new_filename)

def process_spacetime_mesh(load_prefix, save_prefix, *args, **kwargs):
    # Simply move the snapshot data from the load directory to the save
    # directory unchanged
    filename_base = 'Snapshots'

    # Find filenames
    filenames = data_csv.find_filenames(load_prefix, filename_base,
            allow_multiple_files=True)

    for filename in filenames:
        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        # Trim to pre-breaking
        data_array = trim_pre_breaking(data_array)

        # Trim space
        data_array = trim_space(data_array)

        # Save snapshots
        data_csv.save_data(data_array, save_prefix+'Full-Snapshots',
                **data_array.attrs, stack_coords=True)

def trim_trig_verf(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'TrigVerf'

    # Find filenames
    filenames = data_csv.find_filenames(load_prefix, filename_base,
            allow_multiple_files=True)

    for filename in filenames:
        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        # Trim to pre-breaking
        data_array = trim_pre_breaking(data_array)

        # Trim times
        data_array = trim_time(data_array)

        # If nu_bi is float-0, replace it with int-0
        nu_bi = data_array.attrs['nu_bi']
        nu_bi = str(0 if nu_bi==0 else round_sig_figs(nu_bi,3))

        # Save snapshots
        data_csv.save_data(data_array,
                save_prefix+'TrigVerf'+data_array.attrs['solver']+\
                '_nu_bi'+str(nu_bi),
                **data_array.attrs, stack_coords=True)

def trim_long_verf(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'LongVerf'

    # Find filenames
    filenames = data_csv.find_filenames(load_prefix, filename_base,
            allow_multiple_files=True)

    for filename in filenames:
        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        # Trim to pre-breaking
        data_array = trim_pre_breaking(data_array)

        # Trim times
        data_array = trim_time(data_array)

        # If nu_bi is float-0, replace it with int-0
        nu_bi = data_array.attrs['nu_bi']
        nu_bi = str(0 if nu_bi==0 else round_sig_figs(nu_bi,3))

        # Save snapshots
        data_csv.save_data(data_array,
                save_prefix+'LongVerf'+'_nu_bi'+str(nu_bi),
                **data_array.attrs, stack_coords=True)

def process_trig_statistics(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'TrigVerf'

    # Find filenames
    filenames = data_csv.find_filenames(load_prefix, filename_base,
            allow_multiple_files=True)

    for filename in filenames:
        # Create shape statistics
        statistics = generate_statistics(filename)

        # If nu_bi is float-0, replace it with int-0
        nu_bi = statistics.attrs['nu_bi']
        nu_bi = str(0 if nu_bi==0 else round_sig_figs(nu_bi,3))

        # Save statistics
        data_csv.save_data(statistics, save_prefix+'TrigStatistics'+\
                '-'+statistics.attrs['solver']+'_nu_bi'+nu_bi,
                **statistics.attrs)

def process_long_statistics(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'LongVerf'

    # Find filenames
    filenames = data_csv.find_filenames(load_prefix, filename_base,
            allow_multiple_files=True)

    for filename in filenames:
        # Create shape statistics
        statistics = generate_statistics(filename)

        # If nu_bi is float-0, replace it with int-0
        nu_bi = statistics.attrs['nu_bi']
        nu_bi = str(0 if nu_bi==0 else round_sig_figs(nu_bi,3))

        # Save statistics
        data_csv.save_data(statistics, save_prefix+'LongStatistics'+\
                '_nu_bi'+nu_bi,
                **statistics.attrs)

def process_snapshot_slopes(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Snapshots'

    # Find filenames
    filenames = data_csv.find_filenames(load_prefix, filename_base,
            allow_multiple_files=True)

    for filename in filenames:
        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        # Trim to pre-breaking
        data_array = trim_pre_breaking(data_array)

        # Trim times
        data_array = trim_time(data_array)

        # Calculate slopes
        data_array = spatial_xarray_derivative(data_array)

        # Save snapshots
        data_csv.save_data(data_array, save_prefix+'Slopes',
                **data_array.attrs, stack_coords=True)

def process_snapshot_velocities(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Snapshots'

    # Find filenames
    filenames = data_csv.find_filenames(load_prefix, filename_base,
            allow_multiple_files=True)

    for filename in filenames:
        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        # Trim to pre-breaking
        data_array = trim_pre_breaking(data_array)

        # Trim times
        data_array = trim_time(data_array)

        # Calculate water velocities
        data_array = water_velocities(data_array).T
        data_array = data_array.copy(data=data_array*data_array.attrs['eps'])

        # Save snapshots
        data_csv.save_data(data_array, save_prefix+'Water-Velocities',
                **data_array.attrs, stack_coords=True)

def process_froude_dependence(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Snapshots'

    # Find filenames
    filenames = data_csv.find_filenames(load_prefix, filename_base,
            allow_multiple_files=True)

    for filename in filenames:
        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        # Trim to pre-breaking
        data_array = trim_pre_breaking(data_array)

        # Calculate water velocities
        froude_nums = xr.Dataset()
        froude_nums['total_froude'] = froude_number(data_array).max(dim='t*sqrt(g/h)')

        # Calculate froude contribution from leading order terms
        froude_nums['linear_froude'] = froude_number(data_array,
                disable_eps=True, disable_mu=True, disable_gamma=True,
                disable_P=True).max(dim='t*sqrt(g/h)')

        # Calculate froude contribution from flat-bottom, unforced,
        # higher-order terms
        froude_nums['higher_order_froude'] = froude_number(data_array,
                disable_gamma=True, disable_P=True).max(dim='t*sqrt(g/h)') \
                        - froude_nums['linear_froude']

        # Calculate froude contribution from pressure terms
        froude_nums['pressure_froude'] = froude_number(data_array,
                disable_gamma=True).max(dim='t*sqrt(g/h)') \
                        - froude_nums['linear_froude'] \
                        - froude_nums['higher_order_froude']

        # Calculate froude contribution from sloping-bottom terms
        froude_nums['slope_froude'] = froude_nums['total_froude'] \
                - froude_nums['linear_froude'] \
                - froude_nums['higher_order_froude'] \
                - froude_nums['pressure_froude']

        froude_nums.attrs = data_array.attrs

        # Trim results
        initial_peak = find_peak_coords(data_array[{'t*sqrt(g/h)':0}],
                dim_to_search='x/h', num_peaks=1)
        final_peak = find_peak_coords(data_array[{'t*sqrt(g/h)':-1}],
                dim_to_search='x/h', num_peaks=1)

        periodic = data_array.attrs.get('periodic',True)
        if periodic:
            # If initial_peak is in right-half of domain, wrap back to
            # negative coordinates before the left-half of the domain
            left_edge = data_array['x/h'].min()
            xLen,_,_ = get_var_stats(data_array, var='x/h', periodic=periodic)
            midpoint = left_edge + xLen/2
            if initial_peak > midpoint:
                initial_peak = initial_peak - xLen

            # If final_peak is before inital_peak, it has likely wrapped
            # around the domain
            if final_peak < initial_peak:
                final_peak = final_peak + xLen

        froude_nums = froude_nums.where(np.logical_and(
            data_array['x/h'] >= initial_peak,
            data_array['x/h'] <= final_peak), drop=True)

        # Save snapshots
        data_csv.save_data(froude_nums, save_prefix+'Froude-Dependence',
                **data_array.attrs)

def process_slope_statistics(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Snapshots'

    # Find filenames
    filenames = data_csv.find_filenames(load_prefix, filename_base,
            allow_multiple_files=True)

    for filename in filenames:
        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        # Trim to pre-breaking
        data_array = trim_pre_breaking(data_array)

        # Calculate slopes
        slopes = spatial_xarray_derivative(data_array)

        # Create shape statistics
        # Don't calculate inflection height since the inflection point
        # of the slope is where the 3rd derivative of the profile is
        # zero and this is not easily calculated (due to noise)
        statistics = generate_statistics(data_array=slopes,
                save_inflection_heights=False)

        integration_var = signature(generate_statistics).\
                parameters['integration_var'].default
        statistics['min(eta)/h'] = maximum(-slopes,
                var=integration_var)

        # Save statistics
        data_csv.save_data(statistics, save_prefix+'Slope-Statistics',
                **statistics.attrs)

def process_slope_maximums(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Snapshots'

    # Find filenames
    filenames = data_csv.find_filenames(load_prefix, filename_base,
            allow_multiple_files=True)

    for filename in filenames:
        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        # Trim to pre-breaking
        data_array = trim_pre_breaking(data_array)

        # Calculate slopes
        slopes = spatial_xarray_derivative(data_array)

        # Take the absolute value
        slopes = np.abs(slopes)

        # Create shape statistics
        max_slopes = slopes.max(dim='t*sqrt(g/h)')
        max_slopes.attrs = data_array.attrs

        max_slopes.name = 'Slope Maximum'

        # Save statistics
        data_csv.save_data(max_slopes, save_prefix+'Slope-Maximums',
                **max_slopes.attrs)

def print_slope_ratios(load_prefix, save_prefix, *args, **kwargs):
    """
    Print ratio of (abs) highest slope peak to (abs) second-highest
    slope peak.
    """

    filename_base = 'Snapshots'

    # Find filenames
    filenames = data_csv.find_filenames(load_prefix, filename_base,
            allow_multiple_files=True)

    for filename in filenames:

        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        # Trim to pre-breaking
        data_array = trim_pre_breaking(data_array)

        if data_array.attrs['forcing_type'] == 'Jeffreys' and \
                data_array.attrs['mu'] == \
                3/4*data_array.attrs['eps']*data_array.attrs['height']:

            # Calculate slopes
            data_array = spatial_xarray_derivative(data_array)

            ## Print ratio of highest slope peak to second-highest
            peak_coords = find_peak_coords(np.abs(data_array), dim_to_search='x/h', num_peaks=2)

            peaks = data_array.loc[{'x/h':peak_coords}]

            peak_ratios = np.abs(peaks[{'peak_mag_high_to_low':0}] / \
                    peaks[{'peak_mag_high_to_low':1}])

            print('Jeffreys forcing, solitary wave, P='+\
                    str(data_array.attrs['P']))
            print('Steepness ratio: '+str(peak_ratios.max().values))

def print_asym_variance(load_prefix, save_prefix, integrate_time=False,
        plot_variance=True, *args, **kwargs):
    """
    Determine what percent of the variance between
    abs(AsymPpos - AsymPzero) and abs(AsymPneg - AsymPzero) comes
    from the portion of the profile x > 0 compared to x < 0

    Parameters
    ----------
    integrate_time : boolean
        If True, integrate variance over time. If False, only take final
        time. Default is False.
    """

    filename_base = 'Snapshots'

    # Find filenames
    filenames = data_csv.find_filenames(load_prefix, filename_base,
            allow_multiple_files=True)

    statistics_list = []
    attrs_list = []
    for filename in filenames:
        # Create shape statistics
        statistics = generate_statistics(filename,
                asymmetry_partitions=True)

        if statistics.attrs['wave_type'] != 'solitary' or \
                statistics.attrs['forcing_type'] != 'Jeffreys':
                    continue

        # Append statistics to list
        statistics = statistics.assign_coords(statistics.attrs)
        statistics = statistics.expand_dims(list(statistics.attrs.keys()))
        statistics_list.append(statistics)

    # Combine statistics Datasets
    statistics_datasets = xr.combine_by_coords(statistics_list,
            combine_attrs='drop')
    statistics_datasets = statistics_datasets.squeeze(drop=True)

    # Loop through unique Ps, disregarding sign, and not including 0
    for P_abs_val in \
        set(np.abs(statistics_datasets.coords['P'].values)).difference([0]):

        variances = {}
        full_variances = {}

        for asym in ['asymmetry', 'asymmetry_left', 'asymmetry_right']:

            normalized_error = \
                    (np.abs( \
                        statistics_datasets[asym].loc[{'P':P_abs_val}] \
                        - statistics_datasets[asym].loc[{'P':0.0}]) \
                    - np.abs( \
                        statistics_datasets[asym].loc[{'P':-P_abs_val}] \
                        - statistics_datasets[asym].loc[{'P':0.0}]))

            # Take absolute value
            normalized_error = np.abs(normalized_error)
            if integrate_time:
                # At t=0, the denominator is zero, so normalized_error in inf;
                # replace with zero
                normalized_error[np.abs(normalized_error) == np.inf] = 0
                normalized_error = np.nan_to_num(normalized_error)

                tLen, tNum, dt = get_var_stats(statistics_datasets, var='t*sqrt(g/h)',
                    periodic=False)
                integrated_variance = sp.integrate.trapz(normalized_error, dx=dt,
                        axis=0)/(tLen)

                variances[asym] = integrated_variance
            else:
                variances[asym] = normalized_error[{'t*sqrt(g/h)':-1}].values
            full_variances[asym] = normalized_error

        print('abs(P) = '+str(P_abs_val))
        print('Left proportion of variance: '+\
                str(variances['asymmetry_left']/variances['asymmetry']))

        if plot_variance:
            import matplotlib.pyplot as plt
            time = statistics_datasets.coords['t*sqrt(g/h)']
            variance_ratio = (full_variances['asymmetry_left'] \
                    /full_variances['asymmetry'])

            # Only show after t=1, since the early time has 'asymmetry',
            # 'asymmetry_left', and 'asymmetry_right' all approximately
            # zero, and the numerical precision causes issues
            time = time.where(time>1)
            variance_ratio = variance_ratio.where(time>1)

            plt.plot(time, variance_ratio)
            plt.title('Left proportion of variance: abs(P) = '+str(P_abs_val))
            plt.xlabel('t*sqrt(g/h)')

            plt.show()


def main():
    load_prefix = '../Data/Raw/'
    save_prefix = '../Data/Processed/'

    default_params = {
            'eps' : 0.2,
            'mu' : 0.8,
            'P' : 0.05,
            'nu_bi' : 2e-3,
            'psi_P' : 3/4*np.pi,
            'forcing_type' : 'Jeffreys',
            'slope' : 0.015,
            }

    callable_functions = {
            'shape_statistics' : process_shape_statistics,
            'shape_statistics_peak_location' : process_shape_statistics_peak_location,
            'trim_snapshots' : trim_snapshots,
            'snapshot_locations' : snapshot_locations,
            'trim_knowles_validation' : trim_knowles_validation,
            'trim_knowles_findiff_validation' : trim_knowles_findiff_validation,
            'trim_convergence_validation' : trim_convergence_validation,
            'trim_flat_bottom_comoving_validation' : trim_flat_bottom_comoving_validation,
            'trim_flat_bottom_knowles_validation' : trim_flat_bottom_knowles_validation,
            'trim_flat_bottom_forced_validation' : trim_flat_bottom_forced_validation,
            'trim_flat_bottom_boundary_validation' : trim_flat_bottom_boundary_validation,
            'shape_statistics_flat_bottom_forced_validation' : process_shape_statistics_flat_bottom_forced_validation,
            'greens_law_validation' : process_greens_law_validation,
            'shoaling_rate_validation' : process_shoaling_rate_validation,
#            'move_terms' : move_terms,
            'move_metrics' : move_metrics,
#            'trim_trig_verf' : trim_trig_verf,
#            'trim_long_verf' : trim_long_verf,
#            'trig_statistics' : process_trig_statistics,
#            'long_statistics' : process_long_statistics,
            'snapshot_slopes' : process_snapshot_slopes,
            'snapshot_velocities' : process_snapshot_velocities,
            'froude_dependence' : process_froude_dependence,
            'slope_statistics' : process_slope_statistics,
            'slope_max' : process_slope_maximums,
#            'power_spec_vs_kappa' : process_power_spec_vs_kappa,
#            'power_spec_vs_time' : process_power_spec_vs_time,
#            'wavenum_freq' : process_wavenumber_frequency,
#            'depth_varying' : process_depth_varying,
#            'press_varying' : process_press_varying,
            'xt_offset' : process_xt_offset,
#            'biviscosity' : process_biviscosity_variation,
            'spacetime_mesh' : process_spacetime_mesh,
#            'decaying_no_nu_bi' : process_decaying_no_nu_bi,
            'print_slope_ratios' : print_slope_ratios,
            'print_asym_variance' : print_asym_variance,
            }

    if len(sys.argv) == 1:
        # No option provided; run all plots except print functions
        for function in callable_functions.values():
            if function == print_slope_ratios or \
                    function == print_asym_variance:
                        continue
            function(load_prefix, save_prefix, **default_params)

    else:
        if not sys.argv[1] in callable_functions:
            raise ValueError('Command line option must be the name of '+
                'a callable function') from None
        if len(sys.argv) > 2:
            callable_functions[sys.argv[1]](load_prefix, save_prefix,
                    *sys.argv[2:])
        else:
            callable_functions[sys.argv[1]](load_prefix, save_prefix,
                    **default_params)

if __name__ == '__main__':
    main()
