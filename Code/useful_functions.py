import numpy as np
import scipy as sp
import scipy.signal
import xarray as xr
from scipy.fftpack import diff as psdiff

def round_sig_figs(number, num_sig_figs=3):

    # Round to num_sig_figs significant figures
    # Source:
    # https://stackoverflow.com/questions/3410976/
    def round_single_num(number, num_sig_figs):
        if number == 0 or number == np.inf:
            return number
        else:
            result = round(number, num_sig_figs-1-
                    int(np.floor(np.log10(np.absolute(number)))))
        return result

    result = np.vectorize(round_single_num)(number, num_sig_figs)

    # If original input was a scalar, return a scalar
    if np.isscalar(number):
        result = result.item()

    return result

def derivative(u, dx=1, axis=0, order=1, accuracy=4,
        deriv_type='gradient', *args, **kwargs):
    """Calculate the derivative of order 'order'.

    Parameters
    ----------
    u : ndarray
        Data of which to take the derivative.
    dx : float
        Spacing between points in u. Default is 1.
    axis : integer
        Axis along which to take the derivative. Default is 0.
    order : integer
        Order of derivative. Default is 1.
    accuracy : {2,4}
        Order of accuracy for 'periodic_fd'. Default is 4.
    deriv_type : 'gradient', 'FFT', 'findiff', or 'periodic_fd'
        The type of derivative to take. 'gradient' yields a
        non-periodic, finite-difference derivative. 'FFT' yields a
        periodic derivative using the FFT. 'findiff' yields a
        non-periodic, finite-difference derivative from the findiff
        library. 'periodic_fd" yields a periodic, finite-difference
        derivative. Default is 'gradient'.

    """
    if deriv_type == 'gradient':
        # Compute the x derivatives using the finite-difference method
        derivative = u
        for n in range(order):
            # Apply derivative 'order' times
            derivative = np.gradient(derivative, dx, axis=axis,
                    edge_order=2)
    elif deriv_type == 'FFT':
        # We assume u is periodic (ie missing its right endpoint)
        period = u.shape[axis]*dx
        # Compute the x derivatives using the pseudo-spectral method
        derivative = np.apply_along_axis(psdiff, axis=axis, arr=u,
                period=period, order=order)
    elif deriv_type == 'findiff':
        # Compute the x derivatives using the findiff library's
        # finite-difference method
        # Note: findiff calculates the 3rd (and higher) derivative for
        # the point one-away from the boundary strangely (using just a
        # forward derivative) and can cause a blowup if boundary
        # conditions aren't imposed.
        import findiff
        dn_dxn = findiff.FinDiff(axis, dx, order, acc=accuracy)
        derivative = dn_dxn(u)
    elif deriv_type == 'periodic_fd':
        if accuracy == 2:
            # 2nd-order center difference with periodic boundary conditions
            if order == 1:
                u_padded_once = np.concatenate((u[[-1]], u, u[[0]]))
                derivative = (
                        u_padded_once[2:]
                        -u_padded_once[0:-2]
                        )/\
                        (2*dx)
            elif order == 2:
                u_padded_once = np.concatenate((u[[-1]], u, u[[0]]))
                derivative = (
                        u_padded_once[2:]
                        - 2*u_padded_once[1:-1]
                        + u_padded_once[0:-2]
                        )/(dx**2)
            elif order == 3:
                u_padded_twice = np.concatenate((u[-2:], u, u[0:2]))
                derivative = (
                        u_padded_twice[4:]
                        - 2*u_padded_twice[3:-1]
                        + 2*u_padded_twice[1:-3]
                        - u_padded_twice[0:-4]
                        )/(2*dx**3)
            elif order == 4:
                u_padded_twice = np.concatenate((u[-2:], u, u[0:2]))
                derivative = (
                        u_padded_twice[4:]
                        - 4*u_padded_twice[3:-1]
                        + 6*u_padded_twice[2:-2]
                        - 4*u_padded_twice[1:-3]
                        + u_padded_twice[0:-4]
                        )/(dx**4)
            elif order == 5:
                u_padded_thrice = np.concatenate((u[-3:], u, u[0:3]))
                derivative = (
                        u_padded_thrice[6:]
                        - 4*u_padded_thrice[5:-1]
                        + 5*u_padded_thrice[4:-2]
                        - 5*u_padded_thrice[2:-4]
                        + 4*u_padded_thrice[1:-5]
                        - u_padded_thrice[0:-6]
                        )/(2*dx**5)
            elif order == 6:
                u_padded_thrice = np.concatenate((u[-3:], u, u[0:3]))
                derivative = (
                        + 1*u_padded_thrice[6:]
                        - 6*u_padded_thrice[5:-1]
                        + 15*u_padded_thrice[4:-2]
                        - 20*u_padded_thrice[3:-3]
                        + 15*u_padded_thrice[2:-4]
                        - 6*u_padded_thrice[1:-5]
                        + 1*u_padded_thrice[0:-6]
                        )/(dx**6)
            else:
                raise(ValueError("Derivatives of type 'periodic_fd'"+\
                        "are only supported up to order 6, but "+\
                        str(order)+" was given"))
        elif accuracy == 4:
            # 4th-order center difference with periodic boundary conditions
            if order == 1:
                u_padded_twice = np.concatenate((u[-2:], u, u[0:2]))
                derivative = (
                        - 1/12*u_padded_twice[4:]
                        + 2/3*u_padded_twice[3:-1]
                        - 2/3*u_padded_twice[1:-3]
                        + 1/12*u_padded_twice[0:-4]
                        )/\
                        (dx)
            elif order == 2:
                u_padded_twice = np.concatenate((u[-2:], u, u[0:2]))
                derivative = (
                        - 1/12*u_padded_twice[4:]
                        + 4/3*u_padded_twice[3:-1]
                        - 5/2*u_padded_twice[2:-2]
                        + 4/3*u_padded_twice[1:-3]
                        - 1/12*u_padded_twice[0:-4]
                        )/\
                        (dx**2)
            elif order == 3:
                u_padded_thrice = np.concatenate((u[-3:], u, u[0:3]))
                derivative = (
                        - 1/8*u_padded_thrice[6:]
                        + 1*u_padded_thrice[5:-1]
                        - 13/8*u_padded_thrice[4:-2]
                        + 13/8*u_padded_thrice[2:-4]
                        - 1*u_padded_thrice[1:-5]
                        + 1/8*u_padded_thrice[0:-6]
                        )/(dx**3)
            elif order == 4:
                u_padded_thrice = np.concatenate((u[-3:], u, u[0:3]))
                derivative = (
                        - 1/6*u_padded_thrice[6:]
                        + 2*u_padded_thrice[5:-1]
                        - 13/2*u_padded_thrice[4:-2]
                        + 28/3*u_padded_thrice[3:-3]
                        - 13/2*u_padded_thrice[2:-4]
                        + 2*u_padded_thrice[1:-5]
                        - 1/6*u_padded_thrice[0:-6]
                        )/(dx**4)
            elif order == 5:
                u_padded_quatrice = np.concatenate((u[-4:], u, u[0:4]))
                derivative = (
                        - 1/6*u_padded_quatrice[8:]
                        + 3/2*u_padded_quatrice[7:-1]
                        - 13/3*u_padded_quatrice[6:-2]
                        + 29/6*u_padded_quatrice[5:-3]
                        - 29/6*u_padded_quatrice[3:-5]
                        + 13/3*u_padded_quatrice[2:-6]
                        - 3/2*u_padded_quatrice[1:-7]
                        + 1/6*u_padded_quatrice[0:-8]
                        )/(dx**5)
            elif order == 6:
                u_padded_quatrice = np.concatenate((u[-4:], u, u[0:4]))
                derivative = (
                        - 1/4*u_padded_quatrice[8:]
                        + 3*u_padded_quatrice[7:-1]
                        - 13*u_padded_quatrice[6:-2]
                        + 29*u_padded_quatrice[5:-3]
                        - 75/2*u_padded_quatrice[4:-4]
                        + 29*u_padded_quatrice[3:-5]
                        - 13*u_padded_quatrice[2:-6]
                        + 3*u_padded_quatrice[1:-7]
                        - 1/4*u_padded_quatrice[0:-8]
                        )/(dx**6)
            else:
                raise(ValueError("Derivatives of type 'periodic_fd'"+\
                        "are only supported up to order 6, but "+\
                        str(order)+" was given"))
        else:
            raise(ValueError("Derivatives of type 'periodic_fd'"+\
                    "are only supported for accuracies 2 and 4, but "+\
                    str(accuracy)+" was given"))
    else:
        raise(ValueError("'deriv_type' must be either 'gradient',"+\
        "'FFT', 'findiff', or 'periodic_fd', but "+deriv_type+" was given"))

    return derivative

def get_var_stats(profile, var='x/h',periodic=True):
    varNum = profile[var].size
    varLen = float(profile[var].max()-profile[var].min())
    dvar = varLen/(varNum-1)
    if periodic:
        # If the domain in 'var' is assumed periodic, then the last
        # point is not included. That is, only
        # 0, dvar, 2*dvar, ..., (varNum-1)*dvar
        # are provided, but the domain is assumed to have length
        # varNum*dvar. Therefore adjust varLen
        varLen = varNum*dvar
    if not np.isclose(dvar,profile[var][1]-profile[var][0]):
        # Uneven spacing
        dvar = np.diff(profile[var])

    return varLen, varNum, dvar

# This corresponds to h(x) in the text; that is, this is the
# depth (normalized by the initial depth h_0)
# Here, slope is the physical slope (rise in meters)/(run in meters);
# mu = (h/L_0)**2 should be passed to convert from physical slope
# to gamma = slope/sqrt(mu) = (rise in h_0)/(run in L_0)
def depth(x, slope, mu=1, shelf_break=0, slope_break_param=10,
        min_depth=0.1, mirror_domain_boundary=None, **kwargs):
    # Define depth; must have depth(-np.inf) = 1

    # This is the gamma parameter defined by Knowles and Yeh 2018
    # (doi:10.1017/jfm.2018.395)
    gamma = slope/np.sqrt(mu)

    x = np.array(x)

    # The incomplete gamma function is undefined when the second
    # argument is -1, so hard-code it
    if gamma == 0:
        return np.ones(x.shape)

    GammaInc = lambda n,x : sp.special.gammainc(1/n, np.abs(x)**n)*np.sign(x)

    # Choose generalized error function parameter; larger values give a
    # sharper transition between flat and sloping sections
    # Note: Must be a positive number or np.inf
    if slope_break_param > 0:
        n = slope_break_param
    else:
        raise(ValueError('slope_break_parameter must be a positive'+\
                ' number or np.inf, but '+str(slope_break_param)+\
                ' was passed'))

    if n != np.inf:
        # Shift and stretch GammaInc to ensure it goes to 1 for x ->
        # -np.inf, to min_depth for x -> np.inf, has a maximum
        # derivative of gamma, and it is achieved at
        # shelf_break + (1-min_depth)/2/gamma, independent of
        # slope_break_param (ie, the halfway down the beach slope if it
        # were a piecewise linear function with the same parameters)
        # That is, ensure the mid-slope x-location occurs at a constant
        # position.
        depth_ufunc = lambda x : (1+min_depth)/2-(1-min_depth)/2*GammaInc(n,
                gamma/(1-min_depth)*2/n*sp.special.gamma(1/n)*(x-shelf_break)\
                        -sp.special.gamma(1/n)/n)
    else:
        # For np.inf, GammaInc reduces to a piecewise linear function
        PiecewiseLinear = lambda x : -1*(x <= -1) + 1*(x >= 1) +\
                np.where(np.logical_and(np.logical_and(x < 1, x > -1),
                    np.logical_not(np.isinf(x))), x, 0)
        # Simplify 1/n*gamma(1/n) -> 1 as n -> inf limit
        depth_ufunc = lambda x : (1+min_depth)/2-(1-min_depth)/2*PiecewiseLinear(
                gamma/(1-min_depth)*2*(x-shelf_break)-1)

    if mirror_domain_boundary is not None:
        depth = depth_ufunc(x)*(x <= mirror_domain_boundary) \
                + depth_ufunc(2*mirror_domain_boundary-x)*(x > mirror_domain_boundary)
    else:
        depth = depth_ufunc(x)

    return depth

# This corresponds to h'(x) in the text; that is, this is the
# derivative of depth (normalized by the initial depth h_0)
def depth_deriv(x, slope, mu=1, shelf_break=0, slope_break_param=10,
        min_depth=0.1, mirror_domain_boundary=None, **kwargs):

    gamma = slope/np.sqrt(mu)

    x = np.array(x)

    # The incomplete gamma function is undefined when the second
    # argument is -1, so hard-code it
    if gamma == 0:
        return np.zeros(x.shape)

    # Note: gammainc is the regularized incomplete gamma function
    # gammain(n,x) = 1/Gamma(n)*int_0^x e^(-t)*t^(n-1) dt
    # So, it is already divided by Gamma(n)
    GammaIncDeriv = lambda n,x : n*np.exp(-np.abs(x)**n)/sp.special.gamma(1/n)

    # Choose generalized error function parameter; larger values give a
    # sharper transition between flat and sloping sections
    # Note: Must be a positive number or np.inf
    if slope_break_param > 0:
        n = slope_break_param
    else:
        raise(ValueError('slope_break_parameter must be a positive'+\
                ' number or np.inf, but '+str(slope_break_param)+\
                ' was passed'))

    if n != np.inf:
        depth_deriv_ufunc = lambda x : -gamma/n*sp.special.gamma(1/n)*GammaIncDeriv(n,
                gamma/(1-min_depth)*2/n*sp.special.gamma(1/n)*(x-shelf_break)\
                        -sp.special.gamma(1/n)/n)
    else:
        # For np.inf, GammaIncDeriv reduces to a piecewise linear function
        PiecewiseLinearDeriv = lambda x : 0*(x <= -1) + 0*(x >= 1) +\
                np.where(np.logical_and(np.logical_and(x < 1, x > -1),
                    np.logical_not(np.isinf(x))), 1, 0)
        # Simplify 1/n*gamma(1/n) -> 1 as n -> inf limit
        depth_deriv_ufunc = lambda x : -gamma*PiecewiseLinearDeriv(
                gamma/(1-min_depth)*2*(x-shelf_break)-1)

    if mirror_domain_boundary is not None:
        depth_deriv = depth_deriv_ufunc(x)*(x <= mirror_domain_boundary) \
                - depth_deriv_ufunc(2*mirror_domain_boundary-x)*(x > mirror_domain_boundary)
    else:
        depth_deriv = depth_deriv_ufunc(x)

    return depth_deriv

# derivative of depth, calculated automatically (normalized by the initial depth h_0)
def depth_deriv_auto(x, slope, mu=1, shelf_break=0,
        slope_break_param=10, min_depth=0.1,
        mirror_domain_boundary=None, **kwargs):

    depth_deriv = sp.misc.derivative(depth, x, dx=1e-6, args=(slope, mu,
        shelf_break, slope_break_param, min_depth,
        mirror_domain_boundary, *tuple(kwargs.values())))

    return depth_deriv

def find_peak_indices_ufunc(signal, num_peaks, periodic=False, **kwargs):
    # Need to do this to fix a bug in scipy
    signal = signal.copy()

    if periodic:
        # Wrap signal periodically
        signal = np.insert(signal, [0,len(signal)], [signal[-1], signal[0]])
    else:
        # Pad edges with -np.inf to allow find_peaks to check the edges for peaks
        signal = np.pad(signal, 1, mode='constant', constant_values=-np.inf)

    # Find peaks
    peak_indices = sp.signal.find_peaks(signal)[0]

    # Sort the peaks by the value of signal at that location
    peak_indices = peak_indices[np.argsort(
        signal[peak_indices]
        )[::-1]]

    # Decrease indices by one since we inserted an extra element at
    # the beginning (either wrapping for periodic, or padding for
    # aperiodic)
    peak_indices = peak_indices - 1

    # Only include num_peaks peaks
    peak_indices = peak_indices[:num_peaks]

    # If not enough peaks were found, fill in the remaining peak
    # indices with -1
    if peak_indices.size < num_peaks:
        return_indices = -1*np.ones(num_peaks, dtype=int)
        return_indices[:peak_indices.size] = peak_indices
        return return_indices

    return peak_indices

def find_peak_indices(signal, dim_to_search='t*sqrt(g/h)', num_peaks=5,
        only_nonneg_coords=False, center_domain=False, periodic=None):

    if periodic is None:
        if dim_to_search == 'x/h':
            periodic = signal.attrs.get('periodic',True)
        else:
            periodic = False

    if only_nonneg_coords:
        # Only keep peaks where the corresponding dim_to_search
        # coordinate is nonnegative
        signal = signal.where(signal[dim_to_search] >= 0, drop=True)

    if center_domain:
        # Only look for peaks in the middle half of the (assumed)
        # half-open domain [a,b).
        # Useful when the domain contains two full waves, with peaks at
        # the left boundary, middle, and right boundary)
        domain = signal[dim_to_search].values

        _,_,dvar = get_var_stats(signal, var=dim_to_search,
                periodic=periodic)

        # We assume the domain is a half-open interval; temporarily add
        # the upper limit to simplify the calculations
        domain = np.append(domain, domain[-1]+dvar)

        domain_center = (domain.max()+domain.min())/2
        domain_range = (domain.max()-domain.min())
        new_domain_range = domain_range/2
        new_domain_upper_lim = domain_center+new_domain_range/2
        new_domain_lower_lim = domain_center-new_domain_range/2

        # Now remove the upper limit
        new_domain_upper_lim = new_domain_upper_lim - dvar

        signal = signal.where(np.logical_and(
            signal[dim_to_search] >= new_domain_lower_lim,
            signal[dim_to_search] < new_domain_upper_lim
            ), drop=True)

    peak_indices = xr.apply_ufunc(
            find_peak_indices_ufunc,
            signal,
            kwargs={'num_peaks':num_peaks,
                **({'periodic':periodic} if periodic is not None else
                    {})},
            input_core_dims=[[dim_to_search]],
            output_core_dims=[['peak_mag_high_to_low']],
            vectorize=True,
            )

    # Reduce number of dimensions
    peak_indices = peak_indices.squeeze(drop=True)

    return peak_indices

def find_peak_coords(signal, dim_to_search='t*sqrt(g/h)', **kwargs):

    peak_indices = find_peak_indices(signal, dim_to_search=dim_to_search, **kwargs)
    peak_coords = signal[dim_to_search][peak_indices]

    # find_peak_indices returns -1 for any peak not found (ie, if only 2
    # peaks are found but num_peaks=3, the last peak index will be -1)
    # Replace any -1 indices with np.nan coordinates
    peak_coords = xr.where(peak_indices == -1, np.nan, peak_coords)

    if peak_coords.data.size > 1:
        # Remove extraneous dimension
        peak_coords = peak_coords.reset_coords(names=dim_to_search, drop=True)

    return peak_coords

def interpolated_peak_coords(profile, dim_to_search='t*sqrt(g/h)',
        **kwargs):

    peak_indxs = find_peak_indices(profile, dim_to_search=dim_to_search,
            **kwargs)

    # We can do better than simply evaluating profile at the index of
    # its peak to get the peak location by interpolating

    # Get the peak location using a quadratic spline
    def interpolated_peak_coordinate_ufunc(vals, xs, peak_indx, pad=2):

        if peak_indx == -1:
            # find_peak_indices returns -1 for any peak not found (ie, if only 2
            # peaks are found but num_peaks=3, the last peak index will be -1)
            # Replace any -1 indices with np.nan coordinates
            return np.nan

        # Get the roots of the quadratic spline
        # Source: https://stackoverflow.com/a/50373953
        def quadratic_spline_roots(spl):
            roots = []
            knots = spl.get_knots()
            for a, b in zip(knots[:-1], knots[1:]):
                u, v, w = spl(a), spl((a+b)/2), spl(b)
                t = np.roots([u+w-2*v, w-u, 2*v])
                t = t[np.isreal(t) & (np.abs(t) <= 1)]
                roots.extend(t*(b-a)/2 + (b+a)/2)
            return np.array(roots)

        min_indx = max(peak_indx-pad,0)
        max_indx = min(peak_indx+pad+1, vals.size)
        clipped_slice = slice(min_indx,max_indx)
        vals = vals[clipped_slice]
        xs = xs[clipped_slice]
        k = min(xs.size-1,3)

        from scipy.interpolate import InterpolatedUnivariateSpline
        f = InterpolatedUnivariateSpline(xs, vals, k=k)
        cr_pts = quadratic_spline_roots(f.derivative())
        cr_pts = np.append(cr_pts, (xs[0], xs[-1]))  # also check the endpoints of the interval
        cr_vals = f(cr_pts)
        max_index = np.argmax(cr_vals)
        peak_coordinate = cr_pts[max_index]

        peak_coordinate = np.array([peak_coordinate])

        return peak_coordinate

    peak_coordinates = xr.apply_ufunc(
            interpolated_peak_coordinate_ufunc,
            profile,
            profile[dim_to_search],
            peak_indxs,
            input_core_dims=[[dim_to_search],[dim_to_search],[]],
            output_core_dims=[[]],
            vectorize=True,
            )

    # Reduce number of dimensions
    peak_coordinates = peak_coordinates.squeeze(drop=True)

    return peak_coordinates

def spatial_xarray_derivative(profile, var='x/h', **kwargs):
    _,_,dx = get_var_stats(profile, var=var,
            periodic=profile.attrs.get('periodic',True))

    # Calculate spatial derivative
    # \partial eta'/\partial x' = \partial eta/(\partial x)
    # (Primes denote the nondim variables used throughout this solver)
    if type(dx) == float or type(dx) == int:
        if profile.attrs.get('periodic',True):
            spatial_derivative = derivative(profile, dx=dx,
                    deriv_type='periodic_fd', **kwargs)
        else:
            spatial_derivative = derivative(profile, dx=dx,
                    deriv_type='gradient', **kwargs)
    else:
        # If dx is an array, use gradient
        spatial_derivative = derivative(profile, x=profile[var],
                deriv_type='gradient', **kwargs)

    spatial_derivative = xr.DataArray(spatial_derivative, dims=profile.dims,
            coords=profile.coords, attrs=profile.attrs)

    return spatial_derivative

def find_other_dimension(profile, given_dim):
    # Assuming there are only two dimensions, find the dimension other
    # than given_dim
    other_dim = [val for val in profile.dims if val != given_dim][0]

    return other_dim

def find_inflection_coords(signal, dim_to_search='x/h',
        choose_min=False, rel_min_height=1e-2, inflections_to_check=2,
        **kwargs):

    def choose_extremum_peak(peaks, choose_min=True):
        if choose_min:
            # Take right-most peak (ie minimum dim_to_search)
            extremum_peak = peaks.min(dim='peak_mag_high_to_low')
        else:
            # Take right-most peak (ie maximum dim_to_search)
            extremum_peak = peaks.max(dim='peak_mag_high_to_low')
        return extremum_peak

    # Find other dimension
    other_dim = find_other_dimension(signal, dim_to_search)

    # Find maximum value in dim_to_search
    max_values = signal.max(dim=dim_to_search)

    # Take a derivative
    # Use nested dictionary in case kwargs contains 'var'
    deriv_signal = spatial_xarray_derivative(signal,
            **{'var':dim_to_search, 'order':1, **kwargs})

    deriv_xarray = signal.copy(data=deriv_signal)

    # Set any value below max_values*rel_min_height to zero to mask out
    # small amplitude noise which would give spurious inflection points
    deriv_xarray = xr.where(signal < max_values*rel_min_height, 0,
            deriv_xarray)
    deriv_xarray.attrs = signal.attrs

    # Find peak of (absolute value) of derivative; look for two peaks
    # since there should be one on the front and the back of the wave
    inflection_coordinates = interpolated_peak_coords(np.abs(deriv_xarray),
            dim_to_search=dim_to_search, num_peaks=inflections_to_check)

    # Take left/right-most peak (ie maximum/minimum dim_to_search)
    inflection_coordinates = choose_extremum_peak(inflection_coordinates,
            choose_min)

    return inflection_coordinates

def find_inflection_heights(signal, dim_to_search='x/h', **kwargs):

    # Get the peak location using a quadratic spline
    def interpolated_inflection_heights_ufunc(vals, xs,
            inflection_coord):

        f = sp.interpolate.interp1d(xs, vals, bounds_error=False,
                fill_value=np.nan)
        inflection_height = f(inflection_coord)

        inflection_height = np.array([inflection_height])

        return inflection_height

    # Find other dimension
    other_dim = find_other_dimension(signal, dim_to_search)

    inflection_coordinates = find_inflection_coords(signal,
            dim_to_search=dim_to_search, **kwargs)

    # Replace np.nan values with first inflection coordinate as a place
    # holder
    inflection_coordinates_masked = inflection_coordinates.where(
            inflection_coordinates != np.nan,
            other=signal[other_dim][0])

    with np.errstate(invalid='ignore'):
        # Convert from dim_to_search to height
        inflection_heights = xr.apply_ufunc(
            interpolated_inflection_heights_ufunc,
            signal,
            signal[dim_to_search],
            inflection_coordinates,
            input_core_dims=[[dim_to_search],[dim_to_search],[]],
            output_core_dims=[[]],
            vectorize=True,
            )

    # Replace place holders with np.nan
    inflection_heights = xr.where(inflection_coordinates == np.nan,
            np.nan, inflection_heights)

    # Add dim_to_search coordinates
    inflection_heights = inflection_heights.assign_coords(
                    {dim_to_search:inflection_coordinates})

    # Switch to dim_to_search coordinates
    inflection_heights = inflection_heights.swap_dims(
            {other_dim:dim_to_search})

    # Define tolerance as half the (maximum) distance between the dim_to_search
    # coordinates; this should prevent filling in values extraneous grid
    # points
    d_dim_to_search = signal[dim_to_search].diff(dim_to_search).max()/2

    # Sort by dim_to_search coordinate to ensure it is monotonic for
    # reindex
    inflection_heights = inflection_heights.sortby(
            inflection_heights[dim_to_search])

    # Only use unique values of dim_to_search
    _, index = np.unique(inflection_heights[dim_to_search], return_index=True)
    inflection_heights = inflection_heights.isel({dim_to_search:index})

    # Reindex like signal
    inflection_heights = inflection_heights.reindex_like(
            signal[dim_to_search], method='nearest',
            tolerance=d_dim_to_search)

    # Determine min and max inflection_coordinates
    min_inflection_coordinate = inflection_coordinates.min()
    max_inflection_coordinate = inflection_coordinates.max()

    # Set inflection_heights to np.nan outside of this
    # Since we used a d_dim_to_search tolerance when re-indexing, use
    # the same tolerance here to ensure we catch the boundary points
    inflection_heights = inflection_heights.where(
            np.logical_and(
            inflection_heights[dim_to_search]
                >= min_inflection_coordinate - d_dim_to_search,
            inflection_heights[dim_to_search]
                <= max_inflection_coordinate + d_dim_to_search,
            ))

    return inflection_heights

def calculate_froude(profile, x, **kwargs):

    water_velocity = calculate_water_velocity(profile, x, **kwargs)

    # Approximate phase speed as c(x,t) = sqrt(h(x_peak)+max(height))
    phase_speed = calculate_phase_speed(profile, x, **kwargs)

    # The Froude number is defined as
    # u/c = (u'*c0*eps)/(c'*c0) = u'*eps/(c') with u the water velocity
    # and c the phase speed
    # (Primes denote the nondim variables used throughout this solver)
    eps = kwargs['eps']
    froude = (water_velocity.T/phase_speed.T*eps).T

    return froude

def calculate_phase_speed(profile, x, **kwargs):
    # Approximate phase speed as the first-order-corrected shallow-water
    # phase speed c \approx \sqrt(h(x_peak)+max(height)) with
    # x_peak the location of max(height)

    # Find peak location
    peak_indx = find_peak_indices_ufunc(profile, num_peaks=1, **kwargs)
    peak_coord = x[peak_indx]
    peak_height = profile[peak_indx]
    peak_depth = depth(peak_coord, **kwargs)

    # Calculate phase speed
    c = np.sqrt(peak_depth)*(1 + 1/2*kwargs['eps']*peak_height/peak_depth)

    return c

def calculate_water_velocity(profile, x, disable_eps=False,
        disable_mu=False, disable_gamma=False, disable_P=False,
        **kwargs):

    eps = kwargs['eps']
    mu = kwargs['mu']
    gamma = kwargs.get('slope', 0)/np.sqrt(mu)
    P = kwargs.get('P', 0)

    eta = profile

    depths = depth(x, **kwargs)
    depth_derivs = depth_deriv(x, **kwargs)

    # Calculate linear, shallow water phase speed
    c0 = np.sqrt(depths)
    c0x = 1/2/np.sqrt(depths)*depth_derivs

    # Calculate derivatives and integrals
    etax = derivative(eta, order=1, **kwargs)
    etaxx = derivative(eta, order=2, **kwargs)
    # We want \int_{+\infty}^x \eta(x) \dd{x}
    # = \int_{+\infty}^{-\infty} \eta(x) \dd{x} + \int_{-\infty}^x \eta(x) \dd{x}
    # = -\int_{-\infty}^{\infty} \eta(x) \dd{x} + \int_{-\infty}^x \eta(x) \dd{x}
    inteta = sp.integrate.cumulative_trapezoid(profile, x, initial=0,
            axis=0) - sp.integrate.trapezoid(profile, x, axis=0)

    if disable_eps:
        eps = 0
    if disable_mu:
        mu = 0
    if disable_gamma:
        gamma = 0
    if disable_P:
        P = 0

    water_velocity = profile/c0 \
            + eps*(-1/4/c0**3*eta**2+1/2*P/c0*etax) \
            - mu/6*c0**3*etaxx \
            - gamma*c0x/2/c0**2*inteta
# Note: Brun & Kalisch keep the mu*eps and mu*eps**2 terms even though
# they are too small
#            + mu*(c0**3/3-(c0**2+eps*eta)**2/2/c0)*etaxx \
# instead of
#            - mu/6*c0**3*etaxx \

    return water_velocity

def t_linear(x_on_L_0, *args, x0_on_L_0=0, t0_on_L_0=0, p=-1, **kwargs):

    speed = lambda x : np.sqrt(depth(x, *args, **kwargs))
    integrand = lambda x : speed(x)**p

    time = lambda x : sp.integrate.quad(lambda u : integrand(u),
            0, x)[0]

    times =  t0_on_L_0 + np.vectorize(time)(x_on_L_0) \
        - np.vectorize(time)(x0_on_L_0)

    return times

def t_linear_approx(x_on_L_0, *args, x0_on_L_0=0, t0_on_L_0=0, p=-1, **kwargs):
    # From approximating the integral in t_soliton analytically for a
    # planar sloping bottom h = 1 - gamma*x

    if p != -1:
        raise(ValueError('t_linear_approx only implemented for p=-1, '\
                +'but p='+str(p)+' was passed'))

    speed = lambda x : np.sqrt(depth(x, *args, **kwargs))

    slope = args[0]
    from inspect import signature
    mu = kwargs.get('mu', signature(depth).parameters['mu'].default)
    gamma = slope/np.sqrt(mu)

    time = lambda x : -2/gamma*(speed(x))
    times = t0_on_L_0 + time(x_on_L_0) - time(x0_on_L_0)

    return times

def height(x_on_L_0, *args, initial_eta_0_on_h_0=1, x0_on_L_0=0, **kwargs):

    fudge_factor = 1

    height = initial_eta_0_on_h_0*\
            (depth(x_on_L_0, *args, **kwargs)/
                    depth(x0_on_L_0, *args, **kwargs))**(-1*fudge_factor)

    return height

def t_soliton(x_on_L_0, *args, x0_on_L_0=0, t0_on_L_0=0, p=-1,
        height=height, **kwargs):

    fudge_exponent = 1

    speed = lambda x : np.sqrt(depth(x, *args, **kwargs))/(
            1-1/2*height(x, *args, **kwargs)/
            depth(x, *args, **kwargs)**fudge_exponent)

    integrand = lambda x : speed(x)**p
    time = lambda x : sp.integrate.quad(lambda u : integrand(u),
            0, x)[0]

    times =  t0_on_L_0 + np.vectorize(time)(x_on_L_0) \
        - np.vectorize(time)(x0_on_L_0)

    return times

def t_soliton_approx(x_on_L_0, *args, x0_on_L_0=0, t0_on_L_0=0, p=-1, **kwargs):
    # From approximating the integral in t_soliton analytically for a
    # planar sloping bottom h = 1 - gamma*x (using Wolfram Alpha)

    speed_0 = lambda x : np.sqrt(depth(x, *args, **kwargs))

    slope = args[0]
    from inspect import signature
    mu = kwargs.get('mu', signature(depth).parameters['mu'].default)
    gamma = slope/np.sqrt(mu)
    eps = kwargs.get('initial_eta_0_on_h_0',
            signature(height).parameters['initial_eta_0_on_h_0'].default)

    time = lambda x : - (8*speed_0(x)
            +2*2**(1/4)*eps**(1/4)*np.arctan(1-(2**(3/4)*speed_0(x))/eps**(1/4))
            -2*2**(1/4)*eps**(1/4)*np.arctan(1+(2**(3/4)*speed_0(x))/eps**(1/4))
            +2**(1/4)*eps**(1/4)*np.log(np.sqrt(2)*speed_0(x)**2
                -2**(3/4)*speed_0(x)*eps**(1/4) + np.sqrt(eps))
            -2**(1/4)*eps**(1/4)*np.log(np.sqrt(2)*speed_0(x)**2
                +2**(3/4)*speed_0(x)*eps**(1/4) +
                np.sqrt(eps)))/(4*gamma)

    times = t0_on_L_0 + time(x_on_L_0) - time(x0_on_L_0)

    return times

#def scaled_X_to_x(X, *args, p=-5/3, **kwargs):
#
#    if np.all(X == -np.inf):
#        return X
#
#    speed = lambda x : np.sqrt(depth(x, *args, **kwargs))
#    integrand = lambda x : speed(x)**p
#    integral = lambda x : sp.integrate.quad(lambda u : integrand(u),
#            0, x)[0]
#
#    # This equals zero
#    X_definition = lambda x,X : integral(x)-X
#
#    integral = lambda x : sp.integrate.quad(lambda u : integrand(u),
#            0, x)[0]
#
#    # This equals zero
#    X_definition = lambda x,X : integral(x)-X
#
#    def x_linear_approximation(X):
#        from inspect import signature
#        slope = kwargs.get('slope', None)
#        if slope is None:
#            slope = args[0]
#        mu = kwargs.get('mu',
#            signature(depth).parameters['mu'].default)
#        gamma = slope/np.sqrt(mu)
#        shelf_break = kwargs.get('shelf_break',
#            signature(depth).parameters['shelf_break'].default)
#        min_depth = kwargs.get('min_depth',
#            signature(depth).parameters['min_depth'].default)
#        top_of_slope = (1-min_depth)/gamma
#        # Left of shelf_break, depth=1, so X = int_0^x depth**(p/2)(u) du = x
#        # implies x = X
#        if X <= shelf_break:
#            x_left_shelf_break = X
#            return x_left_shelf_break
#        # On the shelf, X = int_0^shelf_break 1*du +
#        # int_(shelf_break)^x (1-gamma*u)**(p/2) du
#        # = shelf_break + 1/gamma/(p/2+1)*(1-(1-gamma*(x-shelf_break))**(p/2+1))
#        # implies x = (1-(1-(X-shelf_break)*gamma*(p/2+1))**(2/(p+2)))/gamma+shelf_break
#        if X > shelf_break and X <= top_of_slope:
#            if slope != 0:
#                x_on_slope = (1-(1-(X-shelf_break)*gamma*(p/2+1))**(2/(p+2)))/gamma+shelf_break
#            else:
#                x_on_slope = X
#            return x_on_slope
#
#        # After the top of slope, X = int_0^shelf_break 1*du +
#        # int_(shelf_break)^(top_of_slope) (1-gamma*u)**(p/2) du +
#        # int_(top_of_slope)^x min_depth**(p/2) du
#        # = shelf_break + INT_SLOPE + min_depth**(p/2)*(x-top_of_slope)
#        # implies x = (X-shelf_break-INT_SLOPE)/min_depth**(p/2)+top_of_slope
#        if X > top_of_slope:
#            INT_SLOPE = 1/gamma/(p/2+1)*(1-(1-gamma*(top_of_slope-shelf_break))**(p/2+1))
#            x_after_top = (X-shelf_break-INT_SLOPE)/min_depth**(p/2)+top_of_slope
#            return x_after_top
#
#    # Solve for x
#    scalar_result = lambda X : sp.optimize.fsolve(lambda
#        x:X_definition(x,X), x0=x_linear_approximation(X),
#        fprime=integrand)
#
#    result = np.vectorize(scalar_result)(X)
#
#    return result
#
