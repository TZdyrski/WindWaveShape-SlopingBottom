#!/usr/bin/env python3
# plotter.py
import sys
import numpy as np
import scipy as sp
import scipy.integrate
import xarray as xr
from cycler import cycler
import matplotlib as mpl
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import zoomed_inset_axes
from mpl_toolkits.axes_grid1.inset_locator import mark_inset
from scipy.optimize import curve_fit, minimize
from pi_formatter import pi_multiple_ticks, float_to_pi
import itertools
import texplot
import data_csv
from inspect import signature
from useful_functions import round_sig_figs, get_var_stats, \
        depth, depth_deriv, find_other_dimension, \
        find_inflection_heights, interpolated_peak_coords, \
        derivative

def property_cycle(num_lines,color_class='sequential'):
    """Generates a property cycle.

    Parameters
    ----------
    num_lines : int
        Number of lines in the cycle.
    color_class : 'sequential', 'inverse_sequential', or 'cyclic'
        Type of color class to use for lines. The 'sequential' option
        uses the 'YlGnBu' color class. The 'inverse_sequential' option
        uses the 'YlGnBu' color class in reverse. The 'cyclic' option
        uses the 'twilight' color class. Default is 'sequential'.

    Returns
    -------
    property_cycle : Cycle
        Property cycle with num_lines elements.

    """

    if color_class == 'sequential':
        # Add 1 to numerator and denominator so we don't go all the way to 0
        # (it's too light to see)
        new_colors = [plt.get_cmap('viridis')(1. * (i)/(num_lines)) for i in
                range(num_lines)]

        linestyles = [*((0,(3+i,i)) for i in range(num_lines))]
    elif color_class == 'inverse_sequential':
        # Add 1 to numerator and denominator so we don't go all the way to 0
        # (it's too light to see)
        new_colors = [plt.get_cmap('viridis')(1. * (i)/(num_lines)) for i in
                reversed(range(num_lines))]

        linestyles = [*((0,(3+i,i)) for i in reversed(range(num_lines)))]
    elif color_class == 'cyclic':
        # Make the colors go from blue to black to red
        MaxColorAbs = 0.4

        new_colors = [plt.get_cmap('twilight')((i-num_lines/2+1/2)*2*
            MaxColorAbs/(num_lines+1)+0.5) for i in range(num_lines)]

        # Make the first half dash-dotted
        linestyles = [*((0,(1,1,3+2*i,1)) for i in reversed(range(round((num_lines-1)/2))))]
        if num_lines % 2 == 1:
            # Make middle one solid
            linestyles.extend([(0,(1,0))])
        # Make the second half dashed
        linestyles.extend([*((0,(3+2*i,2)) for i in range(round((num_lines-1)/2)))])
    else:
        raise(ValueError(
            "color_class must be either 'sequential', "\
                    +"inverse_sequential', or 'cyclic' but "\
                    + color_class+" was given"))

    prop_cycle = cycler('color', new_colors) + cycler('linestyle',
            linestyles)

    return prop_cycle

def annotate_arrow(ax, windLeft=True, wave_type='solitary'):
    if wave_type == 'solitary':
        arrowLeft = np.array([0.025,0.35])
        arrowRight = np.array([0.225,0.35])
        if windLeft:
            arrowLeft = arrowLeft + [0,0.1]
            arrowRight = arrowRight + [0,0.1]
            spacing = np.array([0,-0.225])
        else:
            spacing = np.array([0.75,0.4])
    elif wave_type == 'cnoidal':
        arrowLeft = np.array([0.025,0.35])
        arrowRight = np.array([0.225,0.35])
        if windLeft:
            arrowLeft = arrowLeft + [0,0.1]
            arrowRight = arrowRight + [0,0.1]
            spacing = np.array([0,-0.225])
        else:
            spacing = np.array([0.75,0])
    elif wave_type == 'tail':
        arrowLeft = np.array([0.025,0.1])
        arrowRight = np.array([0.225,0.1])
        spacing = np.array([0.75,0])
    else:
        raise(ValueError("'wave_type' must be either 'solitary' "+\
                "or 'cnoidal' but "+wave_type+" was given"))

    textBottom = (arrowLeft+arrowRight)/2 + np.array([0,0.05])

    # Annotate wave direction
    ax.annotate(r'Phase'+'\n'+r'speed', xy=textBottom, xycoords='axes fraction',
            ha='center',va='bottom',ma='center')
    ax.annotate('', xy=arrowLeft, xytext=arrowRight,
            xycoords="axes fraction", arrowprops={'arrowstyle': '<-',
                'shrinkA':1,'shrinkB':0})

    # Annotate wind direction
    ax.annotate(r'Wind', xy=textBottom+spacing,
            xycoords='axes fraction', ha='center',va='bottom',
            ma='center')
    ax.annotate('', xy=arrowLeft+spacing, xytext=arrowRight+spacing,
            xycoords="axes fraction", arrowprops={
                'arrowstyle': ('<-' if windLeft else '->'),
                'shrinkA':1,'shrinkB':0})

def annotate_title(ax, title, title_pos=(0.025,0.95)):
    textUpperLeft = title_pos
    ax.annotate(title, xy=textUpperLeft, xycoords='axes fraction',
            ha='left',va='top',ma='left')

def label_subplots(ax, label_padding_horz=0.275, label_padding_vert=0):

    if ax.size == 1:
        return

    label_padding_horz = fill_to_shape(label_padding_horz, ax.shape)
    label_padding_vert = fill_to_shape(label_padding_vert, ax.shape)

    for indx in np.ndindex(ax.shape):
        # Convert numerical index to lower case letter (0->a, 1->b, etc)
        indx_num = np.ravel_multi_index(indx,ax.shape)
        indxToAlpha = chr(indx_num+ord('a'))
        subplotLabel = '(' + indxToAlpha + ')'

        # Add subplot labels
        t = ax[indx].text(-label_padding_horz[indx],
                1.0-label_padding_vert[indx], subplotLabel,
                transform=ax[indx].transAxes, va='top',ha='left')

def atleast_2d(input_data):

    # Convert to array so we can transpose
    input_array = np.array(input_data)

    # Transpose, expand, then transpose back so that the new axis is
    # added after the existing one
    array_2d =  np.atleast_2d(input_array.T).T

    return array_2d

def fill_to_shape(scalar, shape):
    if np.isscalar(scalar):
        filled_array = np.empty(shape, dtype=object)
        filled_array.fill(scalar)
        return filled_array
    else:
        return scalar

def convert_x_norm(data_arrays):
    for iy,ix in np.ndindex(data_arrays.shape):
        # Convert from x'/sqrt(mu) = x/h to
        # x'/sqrt(mu)*sqrt(mu)/lambda' = x/lambda
        # (Primes denote the nondim variables used throughout this
        # solver)
        data_arrays[iy,ix] = data_arrays[iy,ix].assign_coords(
                {'x/lambda' : data_arrays[iy,ix]['x/h']*\
                        np.sqrt(float(data_arrays[iy,ix].attrs['mu']))/\
                        float(data_arrays[iy,ix].attrs['wave_length'])
                        })
        # Replace x/h with x/lambda as dimensional coordinate
        data_arrays[iy,ix] = data_arrays[iy,ix].swap_dims({'x/h' :
                'x/lambda'})
        # Remove x/h coordinate
        data_arrays[iy,ix] = data_arrays[iy,ix].drop('x/h')

    return data_arrays

def default_plotter(data_array, x_name, axis):
    axis.plot(data_array[x_name], data_array)

def plot_multiplot_template(data_arrays, x_coordinate, line_coord=None,
        suptitle=None, format_title=False, ax_title=None,
        show_title=False,
        ax_xlabel=None, ax_ylabel=None, color_class=None,
        label_padding_horz=None, label_padding_vert=None,
        sort_lines=True, show_legend=False, legend_title=None,
        title_pos=None,
        round_legend=True, plotter=default_plotter, label_plots=True,
        subplot_adjust_params={}, label_sig_figs=3, legend_sig_figs=2,
        trim_times=None, sharex=True, sharey='row',
        plot_bathymetry=True, columnWidth=False, legend_loc='right',
        bbox_to_anchor_legend=None, ncol_legend=1,
        xlabel_rotation=0,ylabel_rotation=90,
        xlabel_va='top',xlabel_ha='center',
        ylabel_va='bottom',ylabel_ha='center',
        bathymetry_x_scale=1,
        pi_parameters=[]):
    """
    Parameters
    ----------
    data_arrays : ndarray of xarrays
        An ndarray, dimension at most 2, with each element containing
        the xarray data_array for the corresponding subplot.
    """

    if plot_bathymetry:
        new_data_arrays = np.empty((data_arrays.shape[0]+1,
            data_arrays.shape[1]), dtype=object)

        if ax_ylabel is not None:
            ax_ylabel = fill_to_shape(ax_ylabel,data_arrays.shape)
            new_ax_ylabel = np.empty((data_arrays.shape[0]+1,
                data_arrays.shape[1]), dtype=object)

        if ax_title is not None:
            ax_title = fill_to_shape(ax_title,data_arrays.shape)
            new_ax_title = np.empty((data_arrays.shape[0]+1,
                data_arrays.shape[1]), dtype=object)

        if label_padding_horz is not None:
            label_padding_horz = fill_to_shape(label_padding_horz,data_arrays.shape)
            new_label_padding_horz = np.empty((data_arrays.shape[0]+1,
                data_arrays.shape[1]), dtype=object)

        if label_padding_vert is not None:
            label_padding_vert = fill_to_shape(label_padding_vert,data_arrays.shape)
            new_label_padding_vert = np.empty((data_arrays.shape[0]+1,
                data_arrays.shape[1]), dtype=object)

        for ix in range(data_arrays.shape[1]):
            if ax_ylabel is not None:
                new_ax_ylabel[:-1,ix] = ax_ylabel[:,ix]
                new_ax_ylabel[-1,ix] = r'Bathymetry'+'\n'+r'$h/h_0$'

            if ax_title is not None:
                new_ax_title[:-1,ix] = ax_title[:,ix]
                new_ax_title[-1,ix] = ''

            if label_padding_horz is not None:
                new_label_padding_horz[:-1,ix] = label_padding_horz[:,ix]
                new_label_padding_horz[-1,ix] = label_padding_horz[-1,ix]

            if label_padding_vert is not None:
                new_label_padding_vert[:-1,ix] = label_padding_vert[:,ix]
                new_label_padding_vert[-1,ix] = label_padding_vert[-1,ix]

            new_data_arrays[:-1,ix] = data_arrays[:,ix]
            new_data_arrays[-1,ix] = -xr.apply_ufunc(depth,
                    data_arrays[0,ix][x_coordinate]\
                    *np.sqrt(data_arrays[0,ix].attrs['mu'])\
                    *bathymetry_x_scale,
                    kwargs={'slope' : data_arrays[0,ix].attrs['slope'],
                    'mu' : data_arrays[0,ix].attrs['mu'],
                    'mirror_domain_boundary' :
                        data_arrays[0,ix].attrs.get('mirror_domain_boundary', None),
                    **({'shelf_break' :
                        data_arrays[0,ix].attrs.get('shelf_break',
                            None)} if
                        data_arrays[0,ix].attrs.get('shelf_break',
                            None) is not None else {}),
                    **({'slope_break_param' :
                        data_arrays[0,ix].attrs.get('slope_break_param',
                            None)} if
                        data_arrays[0,ix].attrs.get('slope_break_param',
                            None) is not None else {}),
                    **({'min_depth' :
                        data_arrays[0,ix].attrs.get('min_depth', None)}
                        if data_arrays[0,ix].attrs.get('min_depth',
                            None) is not None else {})
                    })

        if ax_ylabel is not None:
            ax_ylabel = new_ax_ylabel
        if ax_title is not None:
            ax_title = new_ax_title
        if label_padding_horz is not None:
            label_padding_horz = new_label_padding_horz
        if label_padding_vert is not None:
            label_padding_vert = new_label_padding_vert
        data_arrays = new_data_arrays

    # Initialize figure
    fig, ax = texplot.newfig(nrows=data_arrays.shape[0],
            ncols=data_arrays.shape[1], sharex=sharex,sharey=sharey,
            columnWidth=columnWidth)

    # Make 2d ndarrays even if only scalars or 1d arrays
    ax = atleast_2d(ax)

    # If data_arrays has shape (1, n), then newfig will return a 1D
    # array of shape (n,). After expanding this to (n,1) with
    # atleast_2d, we need to transpose to ensure it has shape (n,1)
    if data_arrays.shape[0] == 1 and data_arrays.shape[1] > 1:
        ax = ax.T

    # Adjust figure height
    figsize = fig.get_size_inches()
    fig.set_size_inches([figsize[0],figsize[1]*(0.3+0.3*ax.shape[0])])

    # Save parameters into a separate array of dictionaries so we can
    # edit without affecting the dictionary
    parameters = np.empty(ax.shape, dtype=object)

    for iy, ix in np.ndindex(ax.shape):
        parameters[iy,ix] = data_arrays[iy,ix].attrs

        # Convert any the attrs dicts of data_arrays for all parameters in
        # pi_parameters
        for param in set(pi_parameters) & set(parameters[iy,ix].keys()):
            parameters[iy,ix][param] = \
            float_to_pi(float(parameters[iy,ix].get(param,'')))

        # Round parameters to correct number of significant figures
        parameters[iy,ix] = {k: round_sig_figs(v,label_sig_figs) if
                isinstance(v,float) else v for k,v in
                parameters[iy,ix].items()}

        # Label axes and titles
        if ax_xlabel is not None:
            axes_sharing = ax[iy,ix].get_shared_x_axes().get_siblings(ax[iy,ix])
            if iy == ax.shape[0]-1 or len(axes_sharing) == 1:
                ax[iy,ix].set_xlabel(fill_to_shape(ax_xlabel,ax.shape)[iy,ix]\
                        .format(**parameters[iy,ix]),rotation=xlabel_rotation,
                        va=xlabel_va, ha=xlabel_ha)
        if ax_ylabel is not None:
            axes_sharing = ax[iy,ix].get_shared_y_axes().get_siblings(ax[iy,ix])
            if ix == 0 or len(axes_sharing) == 1:
                ax[iy,ix].set_ylabel(fill_to_shape(ax_ylabel,ax.shape)[iy,ix]\
                        .format(**parameters[iy,ix]),rotation=ylabel_rotation,
                        va=ylabel_va, ha=ylabel_ha)
        if ax_title is not None and show_title:
            annotate_title(ax[iy,ix], fill_to_shape(ax_title,
                ax.shape)[iy,ix].format(**parameters[iy,ix]),
                **({'title_pos':title_pos} if title_pos is not None else
                    {}))

        # Set property cycle
        prop_cycle = property_cycle(
                atleast_2d(data_arrays[iy,ix]).shape[1],
                **({'color_class':atleast_2d(fill_to_shape(color_class,ax.shape))[iy,ix]} if
                    color_class is not None else {}),
                )
        ax[iy,ix].set_prop_cycle(prop_cycle)

        # Make 2d ndarrays even if only scalars or 1d arrays
        x_name = fill_to_shape(x_coordinate,ax.shape)[iy,ix]

        if atleast_2d(data_arrays[iy,ix]).shape[1] > 1 and sort_lines:
            if line_coord is None:
                # Get other dimension to sort lines
                line_coord = find_other_dimension(data_arrays[iy,ix], x_name)
            data_array_sorted = \
                    data_arrays[iy,ix].sortby(line_coord)
        else:
            # Only a single line, no need to sort
            data_array_sorted = data_arrays[iy,ix]

        # Plot snapshots
        plotter(data_array_sorted, x_name, ax[iy,ix])

        # Trim xlim if x_coordinate == 't*sqrt(g/h)' to
        # trim_times
        if x_coordinate == 't*sqrt(g/h)' and \
                trim_times is not None:
            ax[iy,ix].set_xlim(right=trim_times)

        # Adjust ticks
        ax[iy,ix].tick_params(which='both', direction='in', bottom=True,
                top=True, left=True, right=True)

    if suptitle is not None:
        if format_title:
            # Use values from first dataset since we assume they all use
            # the same values
            fig.suptitle(suptitle.format(**parameters[0,0]))
        else:
            fig.suptitle(suptitle)

    if label_plots:
        # Add subplot labels
        label_subplots(ax,
                **({'label_padding_horz':label_padding_horz} if
                    label_padding_horz is not None else {}),
                **({'label_padding_vert':label_padding_vert} if
                    label_padding_vert is not None else {}))

    if show_legend:
        # Add legend
        if sort_lines:
            # Use values from first data_array since we assume they all use the same
            # values
            line_labels=data_arrays[0,0].sortby(line_coord)[line_coord].values
        else:
            # Use values from first data_array since we assume they all use the same
            # values
            line_labels=data_arrays[0,0][line_coord].values
        if round_legend:
            line_labels=round_sig_figs(line_labels, legend_sig_figs)

        leg = fig.legend(line_labels, **({'title':legend_title} if
            legend_title is not None else {}), loc=legend_loc,
            **({'bbox_to_anchor':bbox_to_anchor_legend} if
                bbox_to_anchor_legend is not None else {}),
            ncol=ncol_legend)

        # Set alignment in case provided legend_title is multilined
        leg.get_title().set_multialignment('center')

    default_subplot_adjust_params = {'hspace':0, 'wspace':0.2}
    if suptitle is not None:
        default_subplot_adjust_params['top'] = 0.875

    if show_legend:
        default_subplot_adjust_params['right'] = 0.8

    if default_subplot_adjust_params != {}:
        fig.set_tight_layout(False)
        fig.tight_layout()
        fig.subplots_adjust(**{**default_subplot_adjust_params,
            **subplot_adjust_params})

    # Make background transparent
    fig.patch.set_alpha(0)

    return fig

def plot_snapshots_template(data_arrays, norm_by_wavelength=True,
        wind_arrows=True, axes_single_col=True, all_sharey=True,
        show_inflection_points=False, inflections_to_check=None,
        adjust_ax_lims=True, **kwargs):

    # Set axis labels and titles

    ax_xlabel = r'Distance $x/\lambda$' if norm_by_wavelength else\
            r'Distance $x/h_0$'

    ax_ylabel = 'Wave'+'\n'+r'profile $\eta / h_0$'

    for iy,ix in np.ndindex(data_arrays.shape):
        if data_arrays[iy,ix].attrs.get('slope',None) is not None:
            # Calculate gamma parameter from Knowles and Yeh 2018
            gamma = np.sqrt(2/3\
                    *data_arrays[iy,ix].attrs['slope']**2\
                    /data_arrays[iy,ix].attrs['eps'])
            data_arrays[iy,ix].attrs['gamma'] = gamma

    title_string =  r'$\epsilon_0 = {eps}$,'+\
            r' $\mu_0 = {mu}$,'+\
            r' $P /(\rho_w g L_0 \epsilon_0) = {P}$,'+\
            r' $\gamma_0 = {gamma}$'+\
            (r', $\psi_P = {psiP}$' if
                    data_arrays[0,0].attrs.get('forcing_type',None) ==
                    'GM' else '')

    # Convert psiP to fractions of pi
    pi_parameters = ['psiP']

    ax_title = np.empty(data_arrays.shape,dtype=object)
    for iy, ix in np.ndindex(ax_title.shape):
        if iy == 0:
            ax_title[0,ix] = title_string
        else:
            ax_title[iy,ix] = r'$P /(\rho_w g L_0 \epsilon_0) = {P}$'

    x_coordinate = 'x/lambda' if norm_by_wavelength else 'x/h'

    legend_title = r'Time'+'\n'+r'$t \sqrt{g / h_0}$'

    if norm_by_wavelength:
        data_arrays = convert_x_norm(data_arrays)

    # Reorder into a single column
    if axes_single_col:
        data_arrays = data_arrays.reshape((data_arrays.size,1), order='F')
        ax_title = ax_title.reshape((ax_title.size,1), order='F')

    # Plot data
    fig = plot_multiplot_template(**{
        'data_arrays':data_arrays,
        'x_coordinate':x_coordinate,
        'pi_parameters':pi_parameters,
        'ax_title':ax_title,
        'ax_xlabel':ax_xlabel,
        'ax_ylabel':ax_ylabel,
        'show_legend':True,
        'legend_title':legend_title,
        # Put kwargs last so any parameters will overwrite the defaults
        # we've provided
        **kwargs,
        # Provide sharey after kwargs to ensure that yaxes aren't
        # shared, which is necessary since we later manually share the
        # axes
        **({'sharey':'none'} if all_sharey else {}),
        })

    if kwargs.get('plot_bathymetry',True):
        ax = atleast_2d(fig.axes).reshape((data_arrays.shape[0]+1,
            data_arrays.shape[1]))

        if all_sharey:
            for ix in range(ax.shape[1]):
                ax[-1,ix].sharey(ax[-1,0])
                if ix > 0:
                    ax[-1,ix].yaxis.set_tick_params(which='both', labelleft=False, labelright=False)
                    ax[-1,ix].yaxis.offsetText.set_visible(False)
                    ax[-1,ix].yaxis.label.set_visible(False)

        ax = np.delete(ax,-1,0)
    else:
        ax = atleast_2d(fig.axes).reshape(data_arrays.shape)

    if all_sharey:
        # Share all y-axes (don't use sharey=True in plot_multiplot_template
        # since that will make plot_bathymetry share a y-axes also, which we
        # don't want)
        for iy,ix in np.ndindex(ax.shape):
            ax[iy,ix].sharey(ax[0,0])
            if ix > 0:
                ax[iy,ix].yaxis.set_tick_params(which='both', labelleft=False, labelright=False)
                ax[iy,ix].yaxis.offsetText.set_visible(False)
                ax[iy,ix].yaxis.label.set_visible(False)

    # Zoom in on solitary wave
    for iy, ix in np.ndindex(ax.shape):
        if data_arrays[iy,ix].attrs.get('wave_type',None) == 'solitary' \
                and adjust_ax_lims:
            midpoint = \
                    (data_arrays[iy,ix][kwargs.get('x_coordinate',x_coordinate)][-1]
                            +
                            data_arrays[iy,ix][kwargs.get('x_coordinate',x_coordinate)][0])/2
            # Determine half-width
            half_width = 1/np.sqrt(data_arrays[iy,ix].attrs['mu'])

            # Calculate offshore beach break and onshore beach break
            slope = data_arrays[iy,ix].attrs.get('slope',
                    signature(depth).parameters['slope'].default)
            min_depth = data_arrays[iy,ix].attrs.get('min_depth',
                    signature(depth).parameters['min_depth'].default)
            shelf_break = data_arrays[iy,ix].attrs.get('shelf_break',
                    signature(depth).parameters['shelf_break'].default)
            if slope != 0:
                top_of_slope = (1-min_depth)/slope + shelf_break
            else:
                top_of_slope = None

            # Zoom into slope area
            leftLim = shelf_break - 25*half_width
            if (top_of_slope is not None) and (top_of_slope < midpoint):
                rightLim = top_of_slope + 3*half_width
            else:
                rightLim = midpoint

            ax[iy,ix].set_xlim(leftLim,rightLim)

    # Add arrow depicting wind and wave directions
    if wind_arrows:
        for iy, ix in np.ndindex(ax.shape):
            # Only put wind arrows if P is nonzero
            if data_arrays[iy,ix].attrs['P'] != 0:
                annotate_arrow(ax[iy,ix],
                        data_arrays[iy,ix].attrs['P']>0,
                        wave_type=data_arrays[iy,ix].attrs['wave_type'])

    if show_inflection_points:
        for iy,ix in np.ndindex(ax.shape):
            # Use calculated x_coordinate if one wasn't passed to
            # plot_snapshots_template
            x_coordinate = kwargs.get('x_coordinate', x_coordinate)

            # Determine other coordinate
            dim_to_search = find_other_dimension(data_arrays[iy,ix], x_coordinate)

            choose_min = (x_coordinate != 'x/h') and (x_coordinate != 'x/L_0')
            inflection_heights = find_inflection_heights(
                    data_arrays[iy,ix], dim_to_search=x_coordinate,
                    var=x_coordinate,
                    choose_min=choose_min,
                    **({'inflections_to_check':inflections_to_check} if
                        inflections_to_check is not None else {}))

            ax[iy,ix].scatter(inflection_heights[x_coordinate], inflection_heights)

    return fig

def plot_locations_template(data_arrays, **kwargs):

    for iy,ix in np.ndindex(data_arrays.shape):
        # Transpose for plotting
        data_arrays[iy,ix] = data_arrays[iy,ix].T

    x_coordinate = 't*sqrt(g/h)'

    ax_xlabel = r'Time $t \sqrt{{g/h_0}}$'

    legend_title = r'Location $x/h_0$'

    fig = plot_snapshots_template(**{
        'data_arrays':data_arrays,
        'x_coordinate':x_coordinate,
        'plot_bathymetry':False,
        'ax_xlabel':ax_xlabel,
        'legend_title':legend_title,
        'wind_arrows':False,
        'adjust_ax_lims':False,
        # Put kwargs last so any parameters will overwrite the defaults
        # we've provided
        **kwargs,
        })

    return fig

def plot_snapshots_terms_template(data_arrays, **kwargs):

    # Use parameters from first data_array since we assume they're all
    # the same
    norm_by_wavelength = data_arrays[0,0].attrs['wave_type'] \
            == 'cnoidal'

    # Stack terms (generating a new coordinate 'variable' holding the
    # names of the data arrays)
    for indx in np.ndindex(data_arrays.shape):
        data_arrays[indx] = data_arrays[indx].to_array().T

    ax_ylabel = 'Terms'

    # Add more padding on right side for large legend
    subplot_adjust_params = {'right': 0.75}

    label_padding_horz = np.zeros(data_arrays.shape)
    label_padding_horz[:,0] = 0.275
    label_padding_horz[:,1:] = 0.15

    fig = plot_snapshots_template(**{
        'ax_ylabel':ax_ylabel,
        'data_arrays':data_arrays,
        'wind_arrows':False,
        'norm_by_wavelength':norm_by_wavelength,
        'subplot_adjust_params':subplot_adjust_params,
        'sort_lines':False,
        'round_legend':False,
        'line_coord':'variable',
        'legend_title':'',
        'axes_single_col':False,
        'label_padding_horz':label_padding_horz,
        'show_inflection_points':False,
        # Put kwargs last so any parameters will overwrite the defaults
        # we've provided
        **kwargs,
        })

    if kwargs.get('plot_bathymetry',True):
        ax = atleast_2d(fig.axes).reshape((data_arrays.shape[0]+1,
            data_arrays.shape[1]))
        ax = np.delete(ax,-1,0)
    else:
        ax = atleast_2d(fig.axes).reshape(data_arrays.shape)
    for iy,ix in np.ndindex(ax.shape):
        # Put horizontal line at y=0
        ax[iy,ix].axhline(0, color='0.75', zorder=-1)

    return fig

def plot_shape_statistics_template(data_arrays, ax_title=None,
        plot_max_height=None, plot_max_relative_height=None,
        plot_max_slope=None,
        plot_peak_time=None, plot_peak_speed_integrated=None,
        plot_inflection_points=None, plot_peak_speed=None,
        plot_fwhm=None, plot_relative_fwhm=None, plot_fwhm_spatial=None,
        plot_relative_fwhm_spatial=None, plot_skewness=None,
        plot_asymmetry=None, plot_biphase=None,
        plot_ax_title=None, plot_fwhm_hline=False,
        plot_froude=None,
        **kwargs):

    x_coordinate = kwargs.get('x_coordinate')

    # Set axis labels and titles

    for ix in np.ndindex(data_arrays.shape):
        # Define variable-depth maximum
        if 'max(eta)/h' in data_arrays[0].data_vars:
            data_arrays[ix]['max(eta)/h(x)'] = \
                    data_arrays[ix]['max(eta)/h']/\
                    xr.apply_ufunc(depth,
                        data_arrays[ix][x_coordinate]\
                        *np.sqrt(data_arrays[ix].attrs['mu']),
                        kwargs={'slope' : data_arrays[ix].attrs['slope'],
                        'mu' : data_arrays[ix].attrs['mu'],
                        'mirror_domain_boundary' :
                            data_arrays[ix].attrs.get('mirror_domain_boundary', None),
                        **({'shelf_break' :
                            data_arrays[ix].attrs.get('shelf_break',
                                None)} if
                            data_arrays[ix].attrs.get('shelf_break',
                                None) is not None else {}),
                        **({'slope_break_param' :
                            data_arrays[ix].attrs.get('slope_break_param',
                                None)} if
                            data_arrays[ix].attrs.get('slope_break_param',
                                None) is not None else {}),
                        **({'min_depth' :
                            data_arrays[ix].attrs.get('min_depth', None)}
                            if data_arrays[ix].attrs.get('min_depth',
                                None) is not None else {})
                        })

        # Define integrated speed (comparable to t_peak)
        if 'c_peak/sqrt(g*h)' in data_arrays[0].data_vars:
            # Integrate dx/c(x) using cumulative trapezoidal rule
            data_arrays[ix]['int(dx/c(x,t))'] = \
                    data_arrays[ix]['c_peak/sqrt(g*h)'].copy(data=\
                    sp.integrate.cumulative_trapezoid(1/data_arrays[ix]['c_peak/sqrt(g*h)'],
                           x=data_arrays[ix]['c_peak/sqrt(g*h)'][x_coordinate],
                           axis=0,initial=0))

        # Define variable-depth maximum
        if 't_fwhm*sqrt(g/h)' in data_arrays[0].data_vars:
            data_arrays[ix]['t_fwhm*sqrt(g/h(x))'] = \
                    data_arrays[ix]['t_fwhm*sqrt(g/h)']/\
                    np.sqrt(xr.apply_ufunc(depth,
                        data_arrays[ix][x_coordinate]\
                        *np.sqrt(data_arrays[ix].attrs['mu']),
                        kwargs={'slope' : data_arrays[ix].attrs['slope'],
                        'mu' : data_arrays[ix].attrs['mu'],
                        'mirror_domain_boundary' :
                            data_arrays[ix].attrs.get('mirror_domain_boundary', None),
                        **({'shelf_break' :
                            data_arrays[ix].attrs.get('shelf_break',
                                None)} if
                            data_arrays[ix].attrs.get('shelf_break',
                                None) is not None else {}),
                        **({'slope_break_param' :
                            data_arrays[ix].attrs.get('slope_break_param',
                                None)} if
                            data_arrays[ix].attrs.get('slope_break_param',
                                None) is not None else {}),
                        **({'min_depth' :
                            data_arrays[ix].attrs.get('min_depth', None)}
                            if data_arrays[ix].attrs.get('min_depth',
                                None) is not None else {})
                        }))
        # Define variable-depth maximum
        if 'x_fwhm/h' in data_arrays[0].data_vars:
            data_arrays[ix]['x_fwhm/h(x)'] = \
                    data_arrays[ix]['x_fwhm/h']/\
                    xr.apply_ufunc(depth,
                        data_arrays[ix][x_coordinate]\
                        *np.sqrt(data_arrays[ix].attrs['mu']),
                        kwargs={'slope' : data_arrays[ix].attrs['slope'],
                        'mu' : data_arrays[ix].attrs['mu'],
                        'mirror_domain_boundary' :
                            data_arrays[ix].attrs.get('mirror_domain_boundary', None),
                        **({'shelf_break' :
                            data_arrays[ix].attrs.get('shelf_break',
                                None)} if
                            data_arrays[ix].attrs.get('shelf_break',
                                None) is not None else {}),
                        **({'slope_break_param' :
                            data_arrays[ix].attrs.get('slope_break_param',
                                None)} if
                            data_arrays[ix].attrs.get('slope_break_param',
                                None) is not None else {}),
                        **({'min_depth' :
                            data_arrays[ix].attrs.get('min_depth', None)}
                            if data_arrays[ix].attrs.get('min_depth',
                                None) is not None else {})
                        })


    if plot_froude is None:
        plot_froude = 'froude' in data_arrays[0].data_vars
    if plot_max_height is None:
        plot_max_height = 'max(eta)/h' in data_arrays[0].data_vars
    if plot_max_relative_height is None:
        plot_max_relative_height = 'max(eta)/h(x)' in data_arrays[0].data_vars
    if plot_max_slope is None:
        plot_max_slope = 'd(eta)/dx' in data_arrays[0].data_vars
    if plot_peak_time is None:
        plot_peak_time = 't_peak*sqrt(g/h)' in data_arrays[0].data_vars
    if plot_peak_speed_integrated is None:
        plot_peak_time = 'int(dx/c(x,t))' in data_arrays[0].data_vars
    if plot_inflection_points is None:
        plot_inflection_points = 'z_inflection/h' in data_arrays[0].data_vars
    if plot_peak_speed is None:
        plot_peak_speed = 'c_peak/sqrt(g*h)' in data_arrays[0].data_vars
    if plot_fwhm is None:
        plot_fwhm = 't_fwhm*sqrt(g/h)' in data_arrays[0].data_vars
    if plot_relative_fwhm is None:
        plot_relative_fwhm = 't_fwhm*sqrt(g/h(x))' in data_arrays[0].data_vars
    if plot_fwhm_spatial is None:
        plot_fwhm_spatial = 'x_fwhm/h' in data_arrays[0].data_vars
    if plot_relative_fwhm_spatial is None:
        plot_relative_fwhm_spatial = 'x_fwhm/h(x)' in data_arrays[0].data_vars
    if plot_skewness is None:
        plot_skewness = 'skewness' in data_arrays[0].data_vars
    if plot_asymmetry is None:
        plot_asymmetry = 'asymmetry' in data_arrays[0].data_vars
    if plot_biphase is None:
        plot_biphase = 'biphase' in data_arrays[0].data_vars

    if plot_peak_speed:
        for ix in np.ndindex(data_arrays.shape):
            data_arrays[ix]['c_peak/sqrt(g*h(x))'] = \
                    data_arrays[ix]['c_peak/sqrt(g*h)']/\
                    xr.apply_ufunc(depth,
                        data_arrays[ix][x_coordinate]\
                        *np.sqrt(data_arrays[ix].attrs['mu']),
                        kwargs={'slope' : data_arrays[ix].attrs['slope'],
                        'mu' : data_arrays[ix].attrs['mu'],
                        'mirror_domain_boundary' :
                            data_arrays[ix].attrs.get('mirror_domain_boundary', None),
                        **({'shelf_break' :
                            data_arrays[ix].attrs.get('shelf_break',
                                None)} if
                            data_arrays[ix].attrs.get('shelf_break',
                                None) is not None else {}),
                        **({'slope_break_param' :
                            data_arrays[ix].attrs.get('slope_break_param',
                                None)} if
                            data_arrays[ix].attrs.get('slope_break_param',
                                None) is not None else {}),
                        **({'min_depth' :
                            data_arrays[ix].attrs.get('min_depth', None)}
                            if data_arrays[ix].attrs.get('min_depth',
                                None) is not None else {})
                        })

    ax_ylabel_list = []
    if plot_froude:
        ax_ylabel_list.append('Froude'+'\n'+'number'+'\n'+r'$\max_t(\Fr)$')
    if plot_max_height:
        ax_ylabel_list.append('Height'+'\n'+r'$\max_t(\eta)/h_0$')
    if plot_max_relative_height:
        ax_ylabel_list.append('Relative'+'\n'+'height'+'\n'+r'$\max_t(\eta) / h(x)$')
    if plot_max_slope:
        ax_ylabel_list.append('Maximum'+'\n'+'slope'+'\n'+r'$\max_t\abs{{\pdv{{\eta}}{{x}}}}$')
    if plot_peak_time:
        ax_ylabel_list.append('Peak'+'\n'+'time'+'\n'+r'$t_{{\text{{peak}}}} \sqrt{{g/h_0}}$')
    if plot_peak_speed_integrated is None:
        ax_ylabel_list.append('Integrated'+'\n'+'speed'+'\n'+r'$\int dx \sqrt{{g / h_0}} / c_{{\text{{peak}}}}$')
    if plot_inflection_points:
        ax_ylabel_list.append(r'Inflection'+'\n'+r'height'+'\n'+r'$z_{{\text{{inflection}}}}/\max_t(\eta)$')
    if plot_peak_speed:
        ax_ylabel_list.append(r'Peak speed'+'\n'+r'$c_{{\text{{peak}}}}/\sqrt{{g h(x)}}$')
    if plot_fwhm:
        ax_ylabel_list.append('Full width'+'\n'+"half maximum"+'\n'+r'$t_{{\text{{FWHM}}}} \sqrt{{g/h_0}}$')
    if plot_relative_fwhm:
        ax_ylabel_list.append('Full width'+'\n'+"half maximum"+'\n'+r'$t_{{\text{{FWHM}}}} \sqrt{{g/h(x)}}$')
    if plot_fwhm_spatial:
        ax_ylabel_list.append('Full width'+'\n'+"half maximum"+'\n'+r'$L_{{\text{{W}}}} / h_0$')
    if plot_relative_fwhm_spatial:
        ax_ylabel_list.append('Full width'+'\n'+"half maximum"+'\n'+r'$L_{{\text{{W}}}} / h(x)$')
    if plot_skewness:
        ax_ylabel_list.append('Skewness'+'\n'+r'$\Sk/\Sk_0$')
    if plot_asymmetry:
        ax_ylabel_list.append('Asymmetry'+'\n'+'$\As$')
    if plot_biphase:
        ax_ylabel_list.append('Biphase')

    ax_ylabel = np.empty([len(ax_ylabel_list),data_arrays.size],dtype=object)
    ax_ylabel[:,0] = ax_ylabel_list

    if ax_title is not None:
        ax_title_full = fill_to_shape('', (len(ax_ylabel),data_arrays.size))
        ax_title_full[0,:] = ax_title

    data_arrays_rearranged = np.empty((ax_ylabel.shape[0],data_arrays.size),dtype=object)

    for shape_group in range(data_arrays_rearranged.shape[1]):
        split_data_arrays = []
        if plot_froude:
            split_data_arrays.append(data_arrays[shape_group]['froude'])
        if plot_max_height:
            split_data_arrays.append(data_arrays[shape_group]['max(eta)/h'])
        if plot_max_relative_height:
            split_data_arrays.append(data_arrays[shape_group]['max(eta)/h(x)'])
        if plot_max_slope:
            split_data_arrays.append(data_arrays[shape_group]['d(eta)/dx'])
        if plot_peak_time:
            split_data_arrays.append(data_arrays[shape_group]['t_peak*sqrt(g/h)'])
        if plot_peak_speed_integrated is None:
            split_data_arrays.append(data_arrays[shape_group]['int(dx/c(x,t))'])
        if plot_inflection_points:
            split_data_arrays.append(data_arrays[shape_group]['z_inflection/h']\
                            /data_arrays[shape_group]['max(eta)/h'])
        if plot_peak_speed:
            split_data_arrays.append(data_arrays[shape_group]['c_peak/sqrt(g*h(x))'])
        if plot_fwhm:
            split_data_arrays.append(data_arrays[shape_group]['t_fwhm*sqrt(g/h)'])
        if plot_relative_fwhm:
            split_data_arrays.append(data_arrays[shape_group]['t_fwhm*sqrt(g/h(x))'])
        if plot_fwhm_spatial:
            split_data_arrays.append(data_arrays[shape_group]['x_fwhm/h'])
        if plot_relative_fwhm_spatial:
            split_data_arrays.append(data_arrays[shape_group]['x_fwhm/h(x)'])
        if plot_skewness:
            initial_vals = data_arrays[shape_group]['skewness'].\
                    dropna(dim=x_coordinate)[{x_coordinate:0}]
            split_data_arrays.append(data_arrays[shape_group]['skewness']/
                    initial_vals)
        if plot_asymmetry:
            split_data_arrays.append(data_arrays[shape_group]['asymmetry'])
        if plot_biphase:
            split_data_arrays.append(data_arrays[shape_group]['biphase'])

        data_arrays_rearranged[:,shape_group] = split_data_arrays
        for iy in range(data_arrays_rearranged.shape[0]):
            data_arrays_rearranged[iy,shape_group].attrs = \
                    data_arrays[shape_group].attrs

    # Plot data
    fig = plot_multiplot_template(**{
        'data_arrays':data_arrays_rearranged,
        'ax_ylabel':ax_ylabel,
        **({'ax_title':ax_title_full} if ax_title is not None else {}),
        'color_class':'cyclic',
        # Put kwargs last so any parameters will overwrite the defaults
        # we've provided
        **kwargs,
        })

    if kwargs.get('plot_bathymetry',True):
        ax = atleast_2d(fig.axes).reshape((len(ax_ylabel_list)+1,
            data_arrays.size))
        ax = np.delete(ax,-1,0)
    else:
        ax = atleast_2d(fig.axes).reshape((len(ax_ylabel_list),
            data_arrays.size))
    for ix in np.ndindex(ax.shape[1]):
        if plot_max_height:
            # Put horizontal line at y=0.2
            ax[ax_ylabel_list.index('Height'+'\n'+r'$\max_t(\eta)/h_0$'),ix].item().axhline(
                0.2, color='0.75', zorder=-1)

        if plot_froude:
            # Put horizontal line at y=breaking_froude
            ax[ax_ylabel_list.index('Froude'+'\n'+'number'+'\n'+r'$\max_t(\Fr)$'),ix].item().axhline(
                    data_arrays[ix].attrs['breaking_froude'], color='0.75', zorder=-1)

        if plot_skewness:
            # Put horizontal line at y=1
            ax[ax_ylabel_list.index('Skewness'+'\n'+'$\Sk/\Sk_0$'),ix].item().axhline(
                    1, color='0.75', zorder=-1)

        if (plot_fwhm or plot_relative_fwhm) and plot_fwhm_hline:
            # Put horizontal line at unforced, first-order solitary wave FWHM
            # Effective half-width L_0 = h/sqrt(mu) (from Knowles
            # definition)
            # Nondim effective half-width is L_0' = L_0/L_0 = 1
            # (Primes denote the nondim variables used throughout this solver)
            unforced_effective_halfwidth_on_L_0 = 1
            # Unforced solitary = sech(x'/L_half')**2, so HWHM is
            # L_HWHM' = L_half'*sech^-1(sqrt(1/2))
            # = L_half'*cosh^-1(sqrt(2))
            # (Primes denote the nondim variables used throughout this solver)
            unforced_x_hwhm_on_L_0 = unforced_effective_halfwidth_on_L_0*np.arccosh(np.sqrt(2))
            # Convert form half-width L_HWHM' tofull-width
            # L_FWHM' = 2*L_HWHM'
            # Convert from L_FWHM' to
            unforced_x_fwhm_on_L_0 = 2*unforced_x_hwhm_on_L_0
            # (Primes denote the nondim variables used throughout this solver)
            # L_FWHM'/c0 = t_fwhm'
            # (Primes denote the nondim variables used throughout this solver)
            eps = data_arrays[ix].attrs['eps']
            height = data_arrays[ix].attrs.get('height',1)
            mu = data_arrays[ix].attrs.get('mu',(3/4)*height*eps)
            A = data_arrays[ix].attrs.get('A', 1)
            B = data_arrays[ix].attrs.get('B', 3/2*eps)
            F = data_arrays[ix].attrs.get('F', 1)

            # For solitary waves
            m = 1
            K = np.inf
            E = 1

            c0_on_L_0_sqrt_g_h = F/A+2/3*(B/eps)/A*height*eps/m*(1-1/2*m-3/2*E/K)

            if c0_on_L_0_sqrt_g_h != 0:
                unforced_t_fwhm_on_L_0_sqrt_g_h = unforced_x_fwhm_on_L_0/c0_on_L_0_sqrt_g_h
                # Convert from t_fwhm' to
                # t_fwhm'/sqrt(mu) = t_fwhm*sqrt(g/h)
                # (Primes denote the nondim variables used throughout this solver)
                unforced_t_fwhm_sqrt_g_on_h = unforced_t_fwhm_on_L_0_sqrt_g_h/np.sqrt(mu)

                if plot_fwhm:
                    ax[ax_ylabel_list.index(
                        'Full width'+'\n'+"half maximum"+'\n'+r'$t_{{\text{{FWHM}}}} \sqrt{{g/h_0}}$'
                        ),ix].item().axhline(unforced_t_fwhm_sqrt_g_on_h, color='0.75', zorder=-1)
                if plot_relative_fwhm:
                    ax[ax_ylabel_list.index(
                        'Full width'+'\n'+"half maximum"+'\n'+r'$t_{{\text{{FWHM}}}} \sqrt{{g/h(x)}}$'
                        ),ix].item().axhline(unforced_t_fwhm_sqrt_g_on_h, color='0.75', zorder=-1)

        if (plot_fwhm_spatial or plot_relative_fwhm_spatial) and plot_fwhm_hline:
            # Put horizontal line at unforced, first-order solitary wave FWHM
            # Effective half-width L_0 = h/sqrt(mu) (from Knowles
            # definition)
            # Nondim effective half-width is L_0' = L_0/L_0 = 1
            # (Primes denote the nondim variables used throughout this solver)
            unforced_effective_halfwidth_on_L_0 = 1
            # Unforced solitary = sech(x'/L_half')**2, so HWHM is
            # L_HWHM' = L_half'*sech^-1(sqrt(1/2))
            # = L_half'*cosh^-1(sqrt(2))
            # (Primes denote the nondim variables used throughout this solver)
            unforced_x_hwhm_on_L_0 = unforced_effective_halfwidth_on_L_0*np.arccosh(np.sqrt(2))
            # Convert form half-width L_HWHM' tofull-width
            # L_FWHM' = 2*L_HWHM'
            # Convert from L_FWHM' to
            unforced_x_fwhm_on_L_0 = 2*unforced_x_hwhm_on_L_0
            unforced_x_fwhm_on_h_0 = unforced_x_fwhm_on_L_0/np.sqrt(data_arrays[ix].attrs['mu'])
            if plot_fwhm_spatial:
                ax[ax_ylabel_list.index(
                    'Full width'+'\n'+"half maximum"+'\n'+r'$L_{{\text{{W}}}} / h_0$'
                    ),ix].item().axhline(unforced_x_on_h_0, color='0.75', zorder=-1)
            if plot_relative_fwhm_spatial:
                ax[ax_ylabel_list.index(
                    'Full width'+'\n'+"half maximum"+'\n'+r'$L_{{\text{{W}}}} / h(x)$'
                    ),ix].item().axhline(unforced_x_fwhm_on_h_0, color='0.75', zorder=-1)

        if plot_asymmetry:
            # Put horizontal line at y=0
            ax[ax_ylabel_list.index('Asymmetry'+'\n'+r'$\As$'),ix].item().axhline(0,
                    color='0.75', zorder=-1)

        if plot_peak_speed:
            # Put horizontal line at y=1
            ax[ax_ylabel_list.index(
                r'Peak speed'+'\n'+r'$c_{{\text{{peak}}}}/\sqrt{{g h(x)}}$'),
                    ix].item().axhline(1, color='0.75', zorder=-1)
            # Add line showing corresponding flat-bottom speed
            flat_speed = 1 + 1/2*data_arrays[ix]['max(eta)/h(x)']
            ax[ax_ylabel_list.index(
                r'Peak speed'+'\n'+r'$c_{{\text{{peak}}}}/\sqrt{{g h(x)}}$'),
                    ix].item().plot(data_arrays[ix][x_coordinate], flat_speed,
                            c='y')

        if plot_biphase:
            # Put horizontal line at y=0
            biphase_index = ax_ylabel_list.index('Biphase')
            ax[biphase_index,ix].item().axhline(0, color='0.75',
                    zorder=-1)

            # Determine smallest ylim (positive or negative)
            min_ylim = np.amin(np.abs(np.array(\
                    ax[biphase_index,ix].item().get_ylim())))
            # Don't let min_ylim be smaller than 1/2 max_ylim
            minSize = 1/2*np.amax(np.abs(np.array(\
                    ax[biphase_index,ix].item().get_ylim())))
            min_ylim = max([minSize,min_ylim])
            # Determine smallest power of 2, n, such that min_ylim >=
            # pi/2^n
            power_of_two = np.ceil(np.log(np.pi/min_ylim)/np.log(2))
            # Ensure that min_ylim isn't too small (as might happen, for
            # instance, if a plot is a horizontal line so the range of
            # ylim is basically zero)
            if power_of_two < 10:
                # Denominator of pi is 2^(power_of_two)
                pi_denom = 2**power_of_two
                # Set y-ticks as multiples of \pi
                pi_multiple_ticks(ax[biphase_index,ix].item(),'y',
                        1/pi_denom,1/(2*pi_denom))

    return fig

def plot_shape_statistics_vs_time_template(data_arrays, **kwargs):

    # Interpolate data
    for iy in range(data_arrays.shape[0]):
        data_arrays[iy] = data_arrays[iy].interpolate_na(
                't*sqrt(g/h)', method='linear')

    # Set axis labels and titles

    ax_xlabel = r'Distance $x/h_0$'

    # Change coordinates
    for iy in range(data_arrays.shape[0]):
        data_arrays[iy] = data_arrays[iy].interpolate_na(
                't*sqrt(g/h)', method='linear')

    title_string =  r'$\epsilon_0 = {eps}$, $\mu_0 = {mu}$'+\
            (r', $\psi_P = {psiP}$' if
                    data_arrays[0].attrs.get('forcing_type',None) ==
                    'GM' else '')

    ax_title = np.empty(data_arrays.shape,dtype=object)
    for ix in np.ndindex(ax_title.shape):
        ax_title[ix] = title_string

    x_coordinate = 'x/h'

    legend_title = r'Pressure'+'\n'+r'magnitude'+'\n'+\
                        r'$P /(\rho_w g L_0 \epsilon_0)$'

    fig = plot_shape_statistics_template(data_arrays,
            **{
                'ax_xlabel':ax_xlabel,
                'ax_title':ax_title,
                'x_coordinate':x_coordinate,
                'show_legend':True,
                'legend_title':legend_title,
                'legend_sig_figs':3,
                **kwargs})

    return fig

def plot_shape_statistics_vs_depth_template(data_arrays, **kwargs):

    # Set axis labels and titles

    ax_xlabel = r'Depth $h/L_0$'

    title_string =  r'$\epsilon_0 = {eps}$, '+\
            r'$t \sqrt{{g / h_0}} = {t*sqrt(g/h)}$'+\
            (r', $\psi_P = {psiP}$' if
                    data_arrays[0].attrs.get('forcing_type',None) ==
                    'GM' else '')

    ax_title = np.empty(data_arrays.shape,dtype=object)
    for ix in np.ndindex(ax_title.shape):
        ax_title[ix] = title_string

    x_coordinate = 'h/L_0'

    fig = plot_shape_statistics_template(data_arrays,
            **{
                'ax_xlabel':ax_xlabel,
                'ax_title':ax_title,
                'x_coordinate':x_coordinate,
                'color_class':'cyclic',
                **kwargs})

    return fig

def plot_max_slopes_template(data_arrays, **kwargs):

    # Set axis labels and titles

    ax_xlabel = r'Distance $x/h_0$'

    ax_ylabel = r'Maximum'+'\n'+r'slope'+'\n'+r'$\max_t(\partial \eta/ \partial x)$'

    # Convert psiP to fractions of pi
    pi_parameters = ['psiP']

    x_coordinate = 'x/h'

    # Plot P' = P*k/(rho_w*g)/eps
    # (Primes denote the nondim variables used throughout this solver)
    legend_title=r'Pressure magnitude $P /(\rho_w g L_0 \epsilon_0)$'

    # Plot data
    fig = plot_multiplot_template(**{
        'data_arrays':data_arrays,
        'x_coordinate':x_coordinate,
        'format_title':True,
        'pi_parameters':pi_parameters,
        'ax_xlabel':ax_xlabel,
        'ax_ylabel':ax_ylabel,
        'show_legend':True,
        'legend_title':legend_title,
        'legend_sig_figs':3,
        'color_class':'cyclic',
        'legend_loc':'lower center',
        'bbox_to_anchor_legend':(0.5,0),
        'subplot_adjust_params':{'right':0.95, 'bottom':0.45},
        'ncol_legend':3,
        # Put kwargs last so any parameters will overwrite the defaults
        # we've provided
        **kwargs,
        })

    return fig

def plot_break_locations_template(data_arrays, **kwargs):

    # Set axis labels and titles

    ax_xlabel = r'Pressure magnitude $P /(\rho_w g L_0 \epsilon_0)$'

    ax_ylabel = r'Change in pre-breaking'+'\n'+'zone width'+'\n'+\
            r'$\Delta \Lpz/'+\
            r'(\eval{{\Lpz}}_{{P=0}})$'

    ax_title = r'Pre-breaking location'

    x_coordinate = 'P'

    # Negate distance since the offshore-direction is in the
    # $-x$-direction
    for iy,ix in np.ndindex(data_arrays.shape):
        data_arrays[iy,ix] = -data_arrays[iy,ix]

    color_class = kwargs.get('color_class', 'cyclic')

    def scatter_plotter(data_array, x_name, axis):

        legend_dim = list(data_array.dims)
        legend_dim.remove(x_name)
        legend_dim = tuple(legend_dim)
        legend_dim = legend_dim[0]

        # Set property cycle
        prop_cycle = property_cycle( data_array[legend_dim].size,
                color_class=color_class)
        axis.set_prop_cycle(prop_cycle)

        for legend_coord in data_array[legend_dim]:

            axis.scatter(data_array[x_name],
                    data_array.sel({legend_dim:legend_coord}),
                    label=legend_coord)

    # Change xmargin to default
    prior_xmargin = mpl.rcParams['axes.xmargin']
    prior_ymargin = mpl.rcParams['axes.ymargin']
    mpl.rcParams['axes.xmargin'] = mpl.rcParamsDefault['axes.xmargin']
    mpl.rcParams['axes.ymargin'] = 3*mpl.rcParamsDefault['axes.ymargin']

    # Legend title
    legend_title = r'Slope $\beta$'

    # Plot data
    fig = plot_multiplot_template(**{
        'data_arrays':data_arrays,
        'x_coordinate':x_coordinate,
        'format_title':True,
        'ax_xlabel':ax_xlabel,
        'ax_ylabel':ax_ylabel,
        'ax_title':ax_title,
        'plotter':scatter_plotter,
        'show_legend':True,
        'legend_title':legend_title,
        'plot_bathymetry':False,
        'color_class':'cyclic',
        # Put kwargs last so any parameters will overwrite the defaults
        # we've provided
        **kwargs,
        })

    # Revert to prior xmargin
    mpl.rcParams['axes.xmargin'] = prior_xmargin
    mpl.rcParams['axes.ymargin'] = prior_ymargin

    return fig

def plot_shoaling_rate_template(data_arrays, **kwargs):

    # Set axis labels and titles

    ax_xlabel = r'Depth $h(x)/h_0$'

    ax_ylabel = r'Wave height $\max_t(\eta)/\eta_0$'

    x_coordinate = 'depth/h'

    def scatter_plotter(data_array, x_name, axis):

        # Set property cycle
        prop_cycle = property_cycle(data_array[{x_name:0}].size,
                color_class='sequential')
        axis.set_prop_cycle(prop_cycle)

        for iy,ix in np.ndindex(data_array[{x_name:0}].shape):
            axis.scatter(data_array[x_name], data_array[:,ix,iy],
                    s=1,
                    label=r'$\epsilon=$'+\
                            str(data_array[data_array.dims[1]][ix].data)+\
                            ' slope='+\
                            str(data_array[data_array.dims[2]][iy].data))

        axis.set_xscale('log')

    # Plot data
    fig = plot_multiplot_template(**{
        'data_arrays':data_arrays,
        'x_coordinate':x_coordinate,
        'ax_xlabel':ax_xlabel,
        'ax_ylabel':ax_ylabel,
        'plotter':scatter_plotter,
        'plot_bathymetry':False,
        # Put kwargs last so any parameters will overwrite the defaults
        # we've provided
        **kwargs,
        })

    ax = atleast_2d(fig.axes)
    for iy, ix in np.ndindex(ax.shape):
        # Reverse axes
        ax[iy,ix].invert_xaxis()

        # Add lines for Green's law and adiabatic evolution
        depth = data_arrays[iy,ix][x_coordinate]
        # Green's law
        ax[iy,ix].plot(depth, depth**(-1/4), '--', zorder=-1, c='g',
                scaley=False)
        # Adiabatic evolution
        ax[iy,ix].plot(depth, depth**(-1), '--', zorder=-1, c='y',
                scaley=False)
        # Enable legend
        ax[iy,ix].legend()

    return fig

def plot_energy_template(data_arrays, **kwargs):

    # Set axis labels and titles

    ax_xlabel = r'Distance $x / h_0$'

    ax_ylabel = r'Normalized Energy $Ek/(\rho_w g h_0^2)$'

    data_arrays_rearranged = np.empty((1,data_arrays.size),dtype=object)

    for shape_group in range(data_arrays_rearranged.shape[1]):
        split_data_arrays = [
                data_arrays[shape_group]['E/E_0'],
                ]

        data_arrays_rearranged[:,shape_group] = split_data_arrays
        for iy in range(data_arrays_rearranged.shape[0]):
            data_arrays_rearranged[iy,shape_group].attrs = \
                    data_arrays[shape_group].attrs

    # Use parameters from first data_array since we assume they're all
    # the same
    title_string = r'Total Energy: $\epsilon_0 = {eps}$, $\mu_0 = {mu}$'+\
            (r', $\psi_P = {psiP}$' if
                    data_arrays[0].attrs.get('forcing_type',None) ==
                    'GM' else '')

    # Convert psiP to fractions of pi
    pi_parameters = ['psiP']

    if data_arrays.size == 1:
        ax_title = title_string
        suptitle = None
    else:
        suptitle = title_string
        ax_title = None

    x_coordinate = 'x/h'

    # Plot P' = P*k/(rho_w*g)/eps
    # (Primes denote the nondim variables used throughout this solver)
    legend_title=r'Pressure'+'\n'+r'magnitude'+'\n'+r'$P /(\rho_w g L_0 \epsilon_0)$'

    # Plot data
    fig = plot_multiplot_template(**{
        'data_arrays':data_arrays_rearranged,
        'x_coordinate':x_coordinate,
        'suptitle':suptitle,
        'format_title':True,
        'pi_parameters':pi_parameters,
        'ax_title':ax_title,
        'ax_xlabel':ax_xlabel,
        'ax_ylabel':ax_ylabel,
        'show_legend':True,
        'legend_title':legend_title,
        'legend_sig_figs':3,
        'color_class':'cyclic',
        # Put kwargs last so any parameters will overwrite the defaults
        # we've provided
        **kwargs,
        })

    return fig

def plot_power_spec_vs_kappa_template(data_arrays, **kwargs):

    # Set axis labels and titles

    ax_xlabel = r'Harmonic $\kappa/k$'

    # Plot power spectrum \abs{\hat'{eps*eta'}}^2 = \abs{\hat{eta}}^2*k^2_E/h^2
    # (Primes denote the nondim variables used throughout this solver)
    ax_ylabel = r'Energy $\abs{{\hat{{\eta}}}}^2 / (L_0^2 h_0^2)$'

    # Use parameters from first data_array since we assume they're all
    # the same
    suptitle = r'$\epsilon_0={eps}$, $\mu_0 = {mu}$'+\
            (r', $\psi_P = {psiP}$' if
                    data_arrays[0,0].attrs.get('forcing_type',None) ==
                    'GM' else '')

    # Convert psiP to fractions of pi
    pi_parameters = ['psiP']

    # Convert P' = P*k/(rho_w*g)/eps to P'*eps = P*k/(rho_w*g)
    # (Primes denote the nondim variables used throughout this solver)
    title_string = r'$P /(\rho_w g L_0 \epsilon_0) = {P}$'

    ax_title = np.empty(data_arrays.shape,dtype=object)
    for iy, ix in np.ndindex(ax_title.shape):
        if float(data_arrays[iy,ix].attrs['P']) >= 0:
            ax_title[iy,ix] = 'Co-Wind: '+title_string
        else:
            ax_title[iy,ix] = 'Counter-Wind: '+title_string

    x_coordinate = 'kappa/k'

    # Plot data
    fig = plot_multiplot_template(**{
        'data_arrays':data_arrays,
        'x_coordinate':x_coordinate,
        'suptitle':suptitle,
        'format_title':True,
        'pi_parameters':pi_parameters,
        'ax_title':ax_title,
        'ax_xlabel':ax_xlabel,
        'ax_ylabel':ax_ylabel,
        # Put kwargs last so any parameters will overwrite the defaults
        # we've provided
        **kwargs,
        })

    if kwargs.get('plot_bathymetry',True):
        ax = atleast_2d(fig.axes).reshape((data_arrays.shape[0]+1,
            data_arrays.shape[1]))
        ax = np.delete(ax,-1,0)
    else:
        ax = atleast_2d(fig.axes).reshape(data_arrays.shape)
    for iy,ix in np.ndindex(ax.shape):

        if float(data_arrays[iy,ix].attrs['P']) >= 0:
            zoom = 2.5
        else:
            zoom = 10

        # Put insets to zoom-in around second harmonic
        axins = zoomed_inset_axes(ax[iy,ix], zoom=zoom, loc=1)

        # Set property cycle
        prop_cycle = property_cycle(data_arrays[iy,ix].shape[1])
        axins.set_prop_cycle(prop_cycle)

        # Plot in inset
        axins.plot(data_arrays[iy,ix][x_coordinate],data_arrays[iy,ix])

        # Set inset limits
        axins.set_xlim(
                float(data_arrays[iy,ix].attrs['2-mode_left_base']),
                float(data_arrays[iy,ix].attrs['2-mode_right_base']),
                )
        axins.set_ylim(0,
                float(data_arrays[iy,ix].attrs['2-mode_height'])*1.05)

        # Add inset marking lines
        mark_inset(ax[iy,ix], axins, loc1=4, loc2=2, fc="none", ec="0.5")

        # Turn off tick labels
        axins.set_yticklabels([])
        axins.set_xticklabels([])

    # Use values from first dataset since we assume they all use the same
    # values
    leg = fig.legend(np.around(data_arrays[0,0]['t*sqrt(g/h)'].values,1),
            title=r'Time'+'\n'+r'$t \sqrt{g / h_0}$',
            loc='right')
    leg.get_title().set_multialignment('center')

    return fig

def plot_power_spec_vs_time_template(data_arrays, **kwargs):

    # Interpolate data
    for iy, ix in np.ndindex(data_arrays.shape):
        data_arrays[iy,ix] = data_arrays[iy,ix].interpolate_na(
                't*sqrt(g/h)', method='spline')

    # Set axis labels and titles

    ax_xlabel = r'Time $t \sqrt{{g / h_0}}$'

    ax_ylabel = r'\begin{{tabular}}{{c}} Normalized \\'+\
            r'Energy $\abs{{\hat{{\eta}}}}^2 /(L_0^2 h_0^2)$\end{{tabular}}'

    # Use parameters from first data_array since we assume they're all
    # the same
    suptitle = r'$\epsilon_0={eps}$, $\mu_0 = {mu}$'+\
            (r', $\psi_P = {psiP}$' if
                    data_arrays[0,0].attrs.get('forcing_type',None) ==
                    'GM' else '')

    # Convert psiP to fractions of pi
    pi_parameters = ['psiP']

    title_string = r'$P /(\rho_w g L_0 \epsilon_0) = {P}$'

    ax_title = np.empty(data_arrays.shape,dtype=object)
    for iy, ix in np.ndindex(ax_title.shape):
        if float(data_arrays[iy,ix].attrs['P']) >= 0:
            ax_title[iy,ix] = 'Co-Wind: '+title_string
        else:
            ax_title[iy,ix] = 'Counter-Wind: '+title_string

    x_coordinate = 't*sqrt(g/h)'

    # Plot data
    fig = plot_multiplot_template(**{
        'data_arrays':data_arrays,
        'x_coordinate':x_coordinate,
        'suptitle':suptitle,
        'format_title':True,
        'pi_parameters':pi_parameters,
        'ax_title':ax_title,
        'ax_xlabel':ax_xlabel,
        'ax_ylabel':ax_ylabel,
        # Put kwargs last so any parameters will overwrite the defaults
        # we've provided
        **kwargs,
        })

    # Add legend
    leg = fig.legend(['Primary', 'First\nHarmonic', 'Second\nHarmonic'],
            loc='right')
    leg.get_title().set_multialignment('center')


    return fig

def plot_wavenum_freq_template(data_arrays, **kwargs):

    # Set axis labels and titles

    ax_xlabel = r'Harmonic $\kappa/k$'

    ax_ylabel = r'Frequency $\omega/(\epsilon_0 \sqrt{{g / h_0}})$'

    # Use parameters from first data_array since we assume they're all
    # the same
    suptitle = '$\epsilon_0 = {eps}$, $\mu_0 = {mu}$'+\
            (r', $\psi_P = {psiP}$' if
                    data_arrays[0,0].attrs.get('forcing_type',None) ==
                    'GM' else '')

    # Convert psiP to fractions of pi
    pi_parameters = ['psiP']

    title_string = r'$P /(\rho_w g L_0 \epsilon_0) = {P}$'

    ax_title = np.empty(data_arrays.shape,dtype=object)
    for iy, ix in np.ndindex(ax_title.shape):
        if float(data_arrays[iy,ix].attrs['P']) >= 0:
            ax_title[iy,ix] = 'Co-Wind: '+title_string
        else:
            ax_title[iy,ix] = 'Counter-Wind: '+title_string

    x_coordinate = 'kappa/k'

    # Define custom plotter
    def contour_plotter(data_array, x_coord, axis):
        # Generate meshes for contour plot
        omega_mesh,kappa_mesh = np.meshgrid(
                data_array['omega/sqrt(g*h)/k/eps'],
                data_array['kappa/k'],
                )

        cs = axis.contourf(kappa_mesh, omega_mesh, data_array,
                locator=mpl.ticker.SymmetricalLogLocator(
                    linthresh=data_array.max()/1e6,base=10),
                norm=mpl.colors.SymLogNorm(
                    linthresh=data_array.max()/1e6,base=10),
                )

        # Adjust limits
        axis.set_xlim(-3.5,3.5)
        axis.set_ylim(-100,100)

        # Add colorbars
        axis.figure.colorbar(cs ,ax=axis,
                format=mpl.ticker.LogFormatterMathtext())
        return

    # Plot data
    fig = plot_multiplot_template(**{
        'data_arrays':data_arrays,
        'x_coordinate':x_coordinate,
        'suptitle':suptitle,
        'format_title':True,
        'pi_parameters':pi_parameters,
        'ax_title':ax_title,
        'ax_xlabel':ax_xlabel,
        'ax_ylabel':ax_ylabel,
        'plotter':contour_plotter,
        # Put kwargs last so any parameters will overwrite the defaults
        # we've provided
        **kwargs,
        })

    return fig

def plot_xt_offset_template(data_arrays, **kwargs):

    # Use parameters from first data_array since we assume they're all
    # the same
    norm_by_wavelength = data_arrays[0,0].attrs['wave_type'] \
            == 'cnoidal'

    def black_plotter(data_array, x_name, axis):
        axis.plot(data_array[x_name], data_array, linestyle='-', c='k')

    fig = plot_snapshots_template(**{
        'data_arrays':data_arrays,
        'show_legend':False,
        'wind_arrows':False,
        'plotter':black_plotter,
        'norm_by_wavelength':norm_by_wavelength,
        'show_inflection_points':False,
        # Put kwargs last so any parameters will overwrite the defaults
        # we've provided
        **kwargs,
        })

    # Put ticks on right side
    [ax.tick_params(right=True) for ax in fig.axes]

    return fig

def plot_spacetime_mesh_template(data_arrays, norm_by_wavelength=False,
        **kwargs):

    # Set axis labels and titles

    ax_xlabel = r'Time $t \sqrt{{g / h_0}}$'

    ax_ylabel = r'Distance $x/\lambda$' if norm_by_wavelength else\
            r'Distance $x/h_0$'

    title_string =  r'$\epsilon_0 = {eps}$,'+\
            r' $\mu_0 = {mu}$,'+\
            r' $P /(\rho_w g L_0 \epsilon_0) = {P}$'+\
            (r', $\psi_P = {psiP}$' if
                    data_arrays[0,0].attrs.get('forcing_type',None) ==
                    'GM' else '')+\
            (r', Forcing: {forcing_type}' if
                    data_arrays[0,0].attrs.get('forcing_type',None) is
                    not None else '')

    if data_arrays.size == 1:
        ax_title = title_string
        suptitle = None
    else:
        suptitle = title_string
        ax_title = None

    x_coordinate = 'x/lambda' if norm_by_wavelength else 'x/h'

    legend_title = r'Time'+'\n'+r'$t \sqrt{g / h_0}$'

    # Convert psiP to fractions of pi
    pi_parameters = ['psiP']

    if norm_by_wavelength:
        data_arrays = convert_x_norm(data_arrays)

    # Define custom plotter
    def spacetime_mesh_plotter(data_array, x_coord, axis):

        # Generate meshes for contour plot
        t_mesh,x_mesh = np.meshgrid(
                data_array['t*sqrt(g/h)'],
                data_array[x_coord],
                )

        cs = axis.pcolormesh(t_mesh, x_mesh, data_array,
                rasterized=True, shading='nearest')

        # Add colorbars
        axis.figure.colorbar(cs ,ax=axis)
        return

    # It doesn't make sense to include the bathymetry
    kwargs['plot_bathymetry'] = False

    # Plot data
    fig = plot_multiplot_template(**{
        'data_arrays':data_arrays,
        'x_coordinate':x_coordinate,
        'suptitle':suptitle,
        'pi_parameters':pi_parameters,
        'ax_title':ax_title,
        'ax_xlabel':ax_xlabel,
        'ax_ylabel':ax_ylabel,
        'plotter':spacetime_mesh_plotter,
        'subplot_adjust_params':{'right':1},
        # Put kwargs last so any parameters will overwrite the defaults
        # we've provided
        **kwargs,
        })

    return fig

def plot_metrics_mesh_template(data_arrays, norm_by_wavelength=False,
        **kwargs):

    # Set axis labels and titles

    ax_xlabel = r'$x$-step $\Delta x$'

    ax_ylabel = r'$t$-step $\Delta t$'

    title_string =  r'$\epsilon_0 = {eps}$,'+\
            r' $\mu_0 = {mu}$,'+\
            r' $P /(\rho_w g L_0 \epsilon_0) = {P}$'+\
            (r', $\psi_P = {psiP}$' if
                    data_arrays[0,0].attrs.get('forcing_type',None) ==
                    'GM' else '')+\
            (r', Forcing: {forcing_type}' if
                    data_arrays[0,0].attrs.get('forcing_type',None) is
                    not None else '')

    if data_arrays.size == 1:
        ax_title = title_string
        suptitle = None
    else:
        suptitle = title_string
        ax_title = None

    x_coordinate = 'xStep'

    # Convert psiP to fractions of pi
    pi_parameters = ['psiP']

    if norm_by_wavelength:
        data_arrays = convert_x_norm(data_arrays)

    # Define custom plotter
    def log_mesh_plotter(data_array, x_coord, axis):

        def face_center(X):
            """ Takes a 1D array X of size n and returns a 1D array X' of
            size n+1 with each point in X centered between two
            points in X' in log10 space. """
            # Source: matplotlib _axes.py
            X = np.log10(X)
            dX = np.diff(X)/2.
            X = np.hstack((X[0] - dX[0],
                X[:-1] + dX,
                X[-1] + dX[-1]))
            X = 10**X

            return X

        # Generate meshes for contour plot
        t_mesh,x_mesh = np.meshgrid(
                face_center(data_array['tStep']),
                face_center(data_array[x_coord]),
                )

        cs = axis.pcolormesh(x_mesh, t_mesh, data_array,
                rasterized=True,
                shading='flat',
        )

        axis.set_xscale('log')
        axis.set_yscale('log')

        # Add colorbars
        axis.figure.colorbar(cs ,ax=axis)

        return

    # Plot data
    fig = plot_multiplot_template(**{
        'data_arrays':data_arrays,
        'x_coordinate':x_coordinate,
        'suptitle':suptitle,
        'pi_parameters':pi_parameters,
        'ax_title':ax_title,
        'ax_xlabel':ax_xlabel,
        'ax_ylabel':ax_ylabel,
        'plotter':log_mesh_plotter,
        'subplot_adjust_params':{'right':1},
        # Put kwargs last so any parameters will overwrite the defaults
        # we've provided
        **kwargs,
        })

    return fig

def plot_forcing_types_template(data_arrays):
    # Initialize figure
    fig, ax = texplot.newfig(nrows=2,ncols=1,sharex=True,
            sharey=False)

    # Plot eta'/2 = eta/(2*a) = eta/H
    # (Primes denote the nondim variables used throughout this solver)
    ax[0].set_ylabel(r'Elevation $\eta/H$')
    ax[1].set_ylabel(r'\begin{tabular}{c}Pressure $p$\end{tabular}')

    # Plot x'*lambda' = x/L_0/lambda*L_0 = x/lambda
    # (Primes denote the nondim variables used throughout this solver)
    ax[1].set_xlabel(r'Distance $x/\lambda$')

    ax[0].plot(data_arrays[0,0]['x/lambda'],data_arrays[0,0],color='#e7298a')
    ax[1].plot(data_arrays[1,0]['x/lambda'],data_arrays[1,0],label=r'Jeffreys $p_J$',
            color='#8da0cb',linestyle='dashed' )
    ax[1].plot(data_arrays[2,0]['x/lambda'],data_arrays[2,0],label=r'Generalized $p_G$',
            color='#fc8d62',linestyle='solid')

    # Add line depicting $\psi_P$
    WaveLength = data_arrays[0,0].attrs['WaveLength']
    psi_P = data_arrays[0,0].attrs['psi_P']
    ax[1].annotate('', xy=(WaveLength, 0), xytext=(WaveLength*(1-psi_P/(2*np.pi)), 0),
            arrowprops=dict(arrowstyle='|-|, widthA=0.5, widthB=0.5'))
    ax[1].annotate(r'$\psi_P$', xy=(WaveLength*(1-psi_P/(2*np.pi)/2.), 0), ha='center',
            va='bottom')

    # Add subplot labels
    label_subplots(ax)

    # Add legend
    fig.legend(loc='right', bbox_to_anchor=(0.525,0.5))

    # Make background transparent
    fig.patch.set_alpha(0)

    return fig

def plot_trig_verf_no_nu_bi(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'TrigVerf'

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((2,1),dtype=object)

    # Extract data
    for indx_num, solver in enumerate(['Builtin', 'RK3']):
        filename = data_csv.find_filenames(load_prefix, filename_base,
                required_words=[solver, 'nu_bi0'])

        data = data_csv.load_data(filename, stack_coords=True)

        indx = np.unravel_index(indx_num,data_arrays.shape)
        data_arrays[indx] = data

    # Make 2d ndarrays even if only scalars or 1d arrays
    data_arrays = np.atleast_2d(np.array(data_arrays))

    title_string = r'{solver} Solver after exactly 1 Period: '+\
                '$\epsilon_0 = {eps}$, $\mu_0 = {mu}$'+\
            (r', $\psi_P = {psiP}$' if
                    data_arrays[0,0].attrs.get('forcing_type',None) ==
                    'GM' else '')

    fig = plot_snapshots_template(data_arrays, suptitle=None,
            ax_ylabel=np.array([[''],['']]),
            ax_title=np.array([[title_string],[title_string]]),
            wind_arrows=False)

    texplot.savefig(fig,save_prefix+filename_base+'-no-NuBi')

def plot_froude_dependence_template(data_arrays, **kwargs):

    # Convert Datasets to DataArrays
    # $-x$-direction
    for iy,ix in np.ndindex(data_arrays.shape):
        # Scale variables
        data_arrays[iy,ix]['pressure_froude'] = \
            10*data_arrays[iy,ix]['pressure_froude']
        data_arrays[iy,ix]['slope_froude'] = \
            10*data_arrays[iy,ix]['slope_froude']
        # Rename variables
        data_arrays[iy,ix] = data_arrays[iy,ix].rename_vars({
            'total_froude' : 'Full Froude number',
            'linear_froude' : 'Linear term',
            'higher_order_froude' : 'Higher-order terms',
            'pressure_froude' : r'Pressure term $\times 10$',
            'slope_froude' : r'Slope term $\times 10$'})
        data_arrays[iy,ix] = data_arrays[iy,ix].to_array().T

    x_coordinate = 'x/h'

    ax_xlabel = r'Distance $x/h_0$'
    ax_ylabel = r'Froude number $\max_t(\Fr)$'

    subplot_adjust_params = {'right' : 0.65}

    fig = plot_multiplot_template(**{
        'data_arrays':data_arrays,
        'x_coordinate':x_coordinate,
        'plot_bathymetry':False,
        'ax_xlabel':ax_xlabel,
        'ax_ylabel':ax_ylabel,
        'round_legend':False,
        'show_legend':True,
        'subplot_adjust_params':subplot_adjust_params,
        # Put kwargs last so any parameters will overwrite the defaults
        # we've provided
        **kwargs,
        })

    ax = atleast_2d(fig.axes).reshape(data_arrays.shape)
    for iy,ix in np.ndindex(ax.shape):
        # Put horizontal line at y=0
        ax[iy,ix].axhline(0, color='0.75', zorder=-1)
        # Put horizontal line at y=breaking_froude
        ax[iy,ix].axhline(data_arrays[0,0].attrs['breaking_froude'],
                color='0.75', zorder=-1)


    return fig

def plot_trig_statistics_no_nu_bi(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'TrigStatistics'

    # Arrange data and parameters into 1d array for plotting
    data_arrays = np.empty((2),dtype=object)

    solver_names = ['Builtin', 'RK3']

    # Extract data
    for indx_num, solver in enumerate(solver_names):
        filename = data_csv.find_filenames(load_prefix, filename_base,
                required_words=[solver, 'nu_bi0'])

        data = data_csv.load_data(filename, stack_coords=False)

        indx = np.unravel_index(indx_num,data_arrays.shape)
        data_arrays[indx] = data

    title_string = r'Solver after exactly 1 Period: '+\
                '$\epsilon_0 = {eps}$, $\mu_0 = {mu}$'+\
            (r', $\psi_P = {psiP}$' if
                    data_arrays[0].attrs.get('forcing_type',None) ==
                    'GM' else '')

    fig = plot_shape_statistics_vs_time_template(data_arrays,
            suptitle = title_string,
            format_title = True,
            ax_title=solver_names,
            show_legend=False,
            )

    texplot.savefig(fig,save_prefix+filename_base+'-no-NuBi')

def plot_long_verf_solitary_no_nu_bi(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'LongVerf'

    filename = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type':'solitary'}, required_words=['nu_bi0'])

    # Extract data
    data_array = data_csv.load_data(filename, stack_coords=True)

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((1,1),dtype=object)
    data_arrays[0,0] = data_array

    fig = plot_snapshots_template(data_arrays, norm_by_wavelength=False)

    texplot.savefig(fig,save_prefix+'Long-Run-no-NuBi')

def plot_long_verf_cnoidal_no_nu_bi(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'LongVerf'

    filename = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type':'cnoidal'}, required_words=['nu_bi0'])

    # Extract data
    data_array = data_csv.load_data(filename, stack_coords=True)

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((1,1),dtype=object)
    data_arrays[0,0] = data_array

    fig = plot_snapshots_template(data_arrays, norm_by_wavelength=False)

    texplot.savefig(fig,save_prefix+'Long-Run-Cnoidal-no-NuBi')

def plot_long_statistics_solitary_no_nu_bi(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'LongStatistics'

    # Arrange data and parameters into 1d array for plotting
    data_arrays = np.empty((1),dtype=object)

    # Extract data
    filename = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type':'solitary'},
            required_words=['nu_bi0'])

    data_arrays[0] = data_csv.load_data(filename, stack_coords=False)

    fig = plot_shape_statistics_vs_time_template(data_arrays,
            show_legend=False,
            )

    texplot.savefig(fig,save_prefix+filename_base+'-Solitary-no-NuBi')

def plot_long_statistics_cnoidal_no_nu_bi(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'LongStatistics'

    # Arrange data and parameters into 1d array for plotting
    data_arrays = np.empty((1),dtype=object)

    # Extract data
    filename = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type':'cnoidal'},
            required_words=['nu_bi0'])

    data_arrays[0] = data_csv.load_data(filename, stack_coords=False)

    fig = plot_shape_statistics_vs_time_template(data_arrays,
            show_legend=False,
            )

    texplot.savefig(fig,save_prefix+filename_base+'-Cnoidal-no-NuBi')

def plot_trig_verf(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'TrigVerf'

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((2,1),dtype=object)

    # Extract data
    for indx_num, solver in enumerate(['Builtin', 'RK3']):
        filename = data_csv.find_filenames(load_prefix, filename_base,
                required_words=[solver], forbidden_words=['nu_bi0'])

        data = data_csv.load_data(filename, stack_coords=True)

        indx = np.unravel_index(indx_num,data_arrays.shape)
        data_arrays[indx] = data

    # Make 2d ndarrays even if only scalars or 1d arrays
    data_arrays = np.atleast_2d(np.array(data_arrays))

    title_string = r'{solver} Solver after exactly 1 Period: '+\
                '$\epsilon_0 = {eps}$, $\mu_0 = {mu}$'+\
            (r', $\psi_P = {psiP}$' if
                    data_arrays[0,0].attrs.get('forcing_type',None) ==
                    'GM' else '')

    fig = plot_snapshots_template(data_arrays, suptitle=None,
            ax_ylabel=np.array([[''],['']]),
            ax_title=np.array([[title_string],[title_string]]),
            wind_arrows=False)

    texplot.savefig(fig,save_prefix+filename_base)

def plot_trig_statistics(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'TrigStatistics'

    # Arrange data and parameters into 1d array for plotting
    data_arrays = np.empty((2),dtype=object)

    solver_names = ['Builtin', 'RK3']

    # Extract data
    for indx_num, solver in enumerate(solver_names):
        filename = data_csv.find_filenames(load_prefix, filename_base,
                forbidden_words=[solver, 'nu_bi0'])

        data = data_csv.load_data(filename, stack_coords=False)

        indx = np.unravel_index(indx_num,data_arrays.shape)
        data_arrays[indx] = data

    title_string = r'Solver after exactly 1 Period: '+\
                '$\epsilon_0 = {eps}$, $\mu_0 = {mu}$'+\
            (r', $\psi_P = {psiP}$' if
                    data_arrays[0].attrs.get('forcing_type',None) ==
                    'GM' else '')

    fig = plot_shape_statistics_vs_time_template(data_arrays,
            suptitle = title_string,
            format_title = True,
            ax_title=solver_names,
            show_legend=False,
            )

    texplot.savefig(fig,save_prefix+filename_base)

def plot_long_statistics_solitary(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'LongStatistics'

    # Arrange data and parameters into 1d array for plotting
    data_arrays = np.empty((1),dtype=object)

    # Extract data
    filename = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type':'solitary'},
            forbidden_words=['nu_bi0'])

    data_arrays[0] = data_csv.load_data(filename, stack_coords=False)

    fig = plot_shape_statistics_vs_time_template(data_arrays,
            show_legend=False,
            )

    texplot.savefig(fig,save_prefix+filename_base+'-Solitary')

def plot_long_statistics_cnoidal(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'LongStatistics'

    # Arrange data and parameters into 1d array for plotting
    data_arrays = np.empty((1),dtype=object)

    # Extract data
    filename = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type':'cnoidal'},
            forbidden_words=['nu_bi0'])

    data_arrays[0] = data_csv.load_data(filename, stack_coords=False)

    fig = plot_shape_statistics_vs_time_template(data_arrays,
            show_legend=False,
            )

    texplot.savefig(fig,save_prefix+filename_base+'-Cnoidal')

def plot_long_verf_solitary(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'LongVerf'

    filename = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type':'solitary'}, forbidden_words=['nu_bi0'])

    # Extract data
    data_array = data_csv.load_data(filename, stack_coords=True)

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((1,1),dtype=object)
    data_arrays[0,0] = data_array

    fig = plot_snapshots_template(data_arrays, norm_by_wavelength=False)

    texplot.savefig(fig,save_prefix+'Long-Run')

def plot_long_verf_cnoidal(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'LongVerf'

    filename = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type':'cnoidal'}, forbidden_words=['nu_bi0'])

    # Extract data
    data_array = data_csv.load_data(filename, stack_coords=True)

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((1,1),dtype=object)
    data_arrays[0,0] = data_array

    fig = plot_snapshots_template(data_arrays, norm_by_wavelength=False)

    texplot.savefig(fig,save_prefix+'Long-Run-Cnoidal')

def plot_verf_solitary(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Snapshots'

    filename = data_csv.find_filenames(load_prefix, filename_base,
            parameters={**kwargs, 'wave_type':'solitary', 'P':0})

    # Extract data
    data_array = data_csv.load_data(filename, stack_coords=True)

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((1,1),dtype=object)
    data_arrays[0,0] = data_array

    # Plot points, not lines
    def point_plotter(data_array, x_name, axis):
        axis.plot(data_array[x_name], data_array,'.')

    fig = plot_snapshots_template(data_arrays, norm_by_wavelength=False,
            plotter=point_plotter, show_inflection_points=True)

    texplot.savefig(fig,save_prefix+'Solitary-Verf')

def plot_knowles_validation(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Knowles-Validation'

    filename = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type':'solitary', 'P':0})

    # Extract data
    data_array = data_csv.load_data(filename, stack_coords=True)

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((1,1),dtype=object)
    data_arrays[0,0] = data_array

    for iy,ix in np.ndindex(data_arrays.shape):
        # Convert from x'/sqrt(mu) = x/h to
        # Knowles & Yeh (2018) nondim
        # x/h*sqrt(3*H_0*eps/4) = x/L_0 with
        # L_0 = h sqrt(4/(3*H_0*eps))
        # (Primes denote the nondim variables used throughout this
        # solver)
        data_arrays[iy,ix] = data_arrays[iy,ix].assign_coords(
                {'x/L_0' : data_arrays[iy,ix]['x/h']*\
                        np.sqrt(3*\
                        float(data_arrays[iy,ix].attrs.get('height',1))*\
                        float(data_arrays[iy,ix].attrs['eps'])/4)
                        })
        # Replace x/h with x/L_0 as dimensional coordinate
        data_arrays[iy,ix] = data_arrays[iy,ix].swap_dims({'x/h' :
                'x/L_0'})
        # Remove x/h coordinate
        data_arrays[iy,ix] = data_arrays[iy,ix].drop('x/h')

        # Convert from t'/sqrt(mu) = t*sqrt(g/h) to
        # Knowles & Yeh (2018) nondim
        # t*sqrt(g/h)*sqrt(3*H_0*eps/4) = t*sqrt(g*h)/L_0 with
        # L_0 = h sqrt(4/(3*H_0*eps))
        # (Primes denote the nondim variables used throughout this
        # solver)
        data_arrays[iy,ix] = data_arrays[iy,ix].assign_coords(
                {'t*sqrt(g*h)/L_0' : data_arrays[iy,ix]['t*sqrt(g/h)']*\
                        np.sqrt(3*\
                        float(data_arrays[iy,ix].attrs.get('height',1))*\
                        float(data_arrays[iy,ix].attrs['eps'])/4)
                        })
        # Replace t*sqrt(g/h) with t*sqrt(g*h)/L_0 as dimensional coordinate
        data_arrays[iy,ix] = data_arrays[iy,ix].swap_dims({'t*sqrt(g/h)' :
                't*sqrt(g*h)/L_0'})
        # Remove t*sqrt(g/h) coordinate
        data_arrays[iy,ix] = data_arrays[iy,ix].drop('t*sqrt(g/h)')

    # Convert from Knowles & Yeh (2018) nondim
    # x'/sqrt(mu)*sqrt(3*H_0*eps/4) = x/L_0 with
    # L_0 = h sqrt(4/(3*H_0*eps)) to
    # x/L_0*sqrt(4/3/H_0/eps)  = x/h
    # (Primes denote the nondim variables used throughout this
    # solver)
    bathymetry_x_scale = np.sqrt(4/3/(
        float(data_arrays[iy,ix].attrs.get('height',1))*\
        float(data_arrays[0,0].attrs['eps'])))

    # Plot points, not lines
    def point_plotter(data_array, x_name, axis):
        axis.plot(data_array[x_name], data_array,'.')

    fig = plot_snapshots_template(data_arrays, norm_by_wavelength=False,
            plotter=point_plotter, plot_bathymetry=True,
            x_coordinate='x/L_0',
            ax_xlabel=r'Distance $x/L_0$',
            legend_title = r'Time'+'\n'+r'$t \sqrt{g h_0}/L_0$',
            bathymetry_x_scale=bathymetry_x_scale,
            show_inflection_points=True,
            )

    # Zoom in on wave
    ax = atleast_2d(fig.axes)
    for iy, ix in np.ndindex(ax.shape):
        ax[iy,ix].set_xlim(-5,15)

    validation_data = np.loadtxt(open(
        "ValidationDataGenerated/KnowlesYehValidationEta.csv",
        "rb"), delimiter=",")
    validation_x = np.loadtxt(open(
        "ValidationDataGenerated/KnowlesYehValidationX.csv",
        "rb"), delimiter=",")
    validation_t = np.loadtxt(open(
        "ValidationDataGenerated/KnowlesYehValidationT.csv",
        "rb"), delimiter=",")

    validation = xr.DataArray(validation_data,
            dims=['t/sec','x/m'],
            coords={'x/m':validation_x,
               't/sec':validation_t})

    # Only show times t/sec = 16.12,20.15,24.18,28.21
    times = 4.03*np.array([4,5,6,7])
    validation = validation.reindex({'t/sec':times},
            method='nearest')

    h0_div_by_m = 1 # initial depth in meters
    a0_div_by_m = 0.1 # initial amplitude in meters
    L0_div_by_m = h0_div_by_m*np.sqrt(4/3*h0_div_by_m/a0_div_by_m) # L0 in meters

    g_div_by_m_per_sec_sq = 9.81 # gravity in meters per second

    validation = validation.assign_coords(
            {'x/L_0':validation['x/m']/L0_div_by_m,
             't*sqrt(g*h)/L_0':
                validation['t/sec']*np.sqrt(g_div_by_m_per_sec_sq*h0_div_by_m)/L0_div_by_m
                    })

    validation = validation.swap_dims({'x/m':'x/L_0','t/sec':'t*sqrt(g*h)/L_0'})
    validation = validation.drop_vars(['x/m','t/sec'])

    ax[0,0].plot(validation['x/L_0'],validation.T, c='k')

    texplot.savefig(fig,save_prefix+'Knowles-Validation')

    validation = validation.reindex_like(data_arrays[0,0],
            method='nearest')

    # Subtract last time from first time
    difference_me_knowles = data_arrays[0,0] - validation

    xLen,_,dx = get_var_stats(data_arrays[0,0], var='x/L_0',
            periodic=data_arrays[0,0].attrs.get('periodic', True))

    # Take the L2 norm
    L2diff_me_knowles = scipy.integrate.trapz(difference_me_knowles**2,
            dx=dx, axis=0)/(xLen)

    # Normalize by the original L2 norm
    L2orig = scipy.integrate.trapz(
            data_arrays[0,0][{'t*sqrt(g*h)/L_0':0}]**2, dx=dx,
            axis=0)/(xLen)

    L2ratio_me_knowles = np.sqrt(L2diff_me_knowles/L2orig)

    print('Normalized, RMS between mine and Knowles '\
            'at times '+str(data_arrays[0,0]['t*sqrt(g*h)/L_0'].values)+\
            ' is '+str(L2ratio_me_knowles))

def plot_knowles_findiff_validation(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Knowles-Findiff-Validation'

    filename = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type':'solitary', 'P':0})

    # Extract data
    data_array = data_csv.load_data(filename, stack_coords=True)

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((1,1),dtype=object)
    data_arrays[0,0] = data_array

    # Plot points, not lines
    def point_plotter(data_array, x_name, axis):
        axis.plot(data_array[x_name], data_array,'.')

    fig = plot_snapshots_template(data_arrays, norm_by_wavelength=False,
            plotter=point_plotter, plot_bathymetry=True)

    # Zoom in on wave
    ax = atleast_2d(fig.axes)
    L0_div_h0 = 1/np.sqrt(data_arrays[0,0].attrs['mu'])
    for iy, ix in np.ndindex(ax.shape):
        ax[iy,ix].set_xlim(-5*L0_div_h0 ,15*L0_div_h0)

    validation_data = np.loadtxt(open(
        "ValidationDataGenerated/KnowlesYehValidationEta.csv",
        "rb"), delimiter=",")
    validation_x = np.loadtxt(open(
        "ValidationDataGenerated/KnowlesYehValidationX.csv",
        "rb"), delimiter=",")
    validation_t = np.loadtxt(open(
        "ValidationDataGenerated/KnowlesYehValidationT.csv",
        "rb"), delimiter=",")

    validation = xr.DataArray(validation_data,
            dims=['t/sec','x/m'],
            coords={'x/m':validation_x,
               't/sec':validation_t})

    h0_div_by_m = 1 # initial depth in meters
    a0_div_by_m = 0.1 # initial amplitude in meters
    L0_div_by_m = h0_div_by_m*np.sqrt(4/3*h0_div_by_m/a0_div_by_m) # L0 in meters

    g_div_by_m_per_sec_sq = 9.81 # gravity in meters per second

    validation = validation.assign_coords(
            {'x/h':validation['x/m']/h0_div_by_m,
             't*sqrt(g/h)':
                validation['t/sec']*np.sqrt(g_div_by_m_per_sec_sq/h0_div_by_m)})

    validation = validation.swap_dims({'x/m':'x/h','t/sec':'t*sqrt(g/h)'})
    validation = validation.drop_vars(['x/m','t/sec'])

    # Match times
    validation = validation.reindex_like(data_arrays[0,0]['t*sqrt(g/h)'],
            method='nearest')

    # Match position
    validation = validation.interp_like(data_arrays[0,0]['x/h'])

    ax[0,0].plot(validation['x/h'],validation.T, c='k')

    texplot.savefig(fig,save_prefix+'Knowles-Findiff-Validation')

    # Subtract last time from first time
    difference_me_knowles = data_arrays[0,0] - validation

    # Knowles doesn't give the full, mirrored domain, so drop the
    # out-of-bounds values
    difference_me_knowles = difference_me_knowles.dropna('x/h')

    xLen,_,dx = get_var_stats(difference_me_knowles, var='x/h',
            periodic=data_arrays[0,0].attrs.get('periodic', True))

    # Take the L2 norm
    L2diff_me_knowles = scipy.integrate.trapz(difference_me_knowles**2,
            dx=dx, axis=0)/(xLen)

    # Normalize by the original L2 norm
    L2orig = scipy.integrate.trapz(
            data_arrays[0,0][{'t*sqrt(g/h)':0}]**2, dx=dx,
            axis=0)/(xLen)

    L2ratio_me_knowles = np.sqrt(L2diff_me_knowles/L2orig)

    print('Normalized, RMS between mine (findiff) and Knowles '\
            'at times '+str(data_arrays[0,0]['t*sqrt(g/h)'].values)+\
            ' is '+str(L2ratio_me_knowles))

    maximum = data_array.max(dim='x/h')
    minimum = data_array.min(dim='x/h')
    height_me = maximum - minimum

    maximum = validation.max(dim='x/h')
    minimum = validation.min(dim='x/h')
    height_knowles = maximum - minimum

    heightRatio = height_me[{'t*sqrt(g/h)':-1}]/\
            height_knowles[{'t*sqrt(g/h)':-1}]

    print('One minus ratio of height (max-min) between me and Knowles at t*sqrt(g/h)='+\
            str(data_arrays[0,0]['t*sqrt(g/h)'][{'t*sqrt(g/h)':-1}].values)+': '+\
            str(1-heightRatio.values))

def plot_flat_bottom_comoving_validation(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Flat-Bottom-Comoving-Validation'

    filename = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type':'solitary', 'P':0})

    # Extract data
    data_array = data_csv.load_data(filename, stack_coords=True)

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((1,1),dtype=object)
    data_arrays[0,0] = data_array

    # Plot points, not lines
    def point_plotter(data_array, x_name, axis):
        axis.plot(data_array[x_name], data_array,'.')

    fig = plot_snapshots_template(data_arrays, norm_by_wavelength=False,
            plotter=point_plotter, plot_bathymetry=False,
            adjust_ax_lims=False)

    texplot.savefig(fig,save_prefix+'Flat-Bottom-Comoving-Validation')

def plot_flat_bottom_knowles_validation(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Flat-Bottom-Knowles-Validation'

    filename = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type':'solitary', 'P':0})

    # Extract data
    data_array = data_csv.load_data(filename, stack_coords=True)

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((1,1),dtype=object)
    data_arrays[0,0] = data_array

    for iy,ix in np.ndindex(data_arrays.shape):
        # Convert from x'/sqrt(mu) = x/h to
        # Knowles & Yeh (2018) nondim
        # x/h*sqrt(3*H_0*eps/4) = x/L_0 with
        # L_0 = h sqrt(4/(3*H_0*eps))
        # (Primes denote the nondim variables used throughout this
        # solver)
        data_arrays[iy,ix] = data_arrays[iy,ix].assign_coords(
                {'x/L_0' : data_arrays[iy,ix]['x/h']*\
                        np.sqrt(3*\
                        float(data_arrays[iy,ix].attrs.get('height',1))*\
                        float(data_arrays[iy,ix].attrs['eps'])/4)
                        })
        # Replace x/h with x/L_0 as dimensional coordinate
        data_arrays[iy,ix] = data_arrays[iy,ix].swap_dims({'x/h' :
                'x/L_0'})
        # Remove x/h coordinate
        data_arrays[iy,ix] = data_arrays[iy,ix].drop('x/h')

        # Convert from t'/sqrt(mu) = t*sqrt(g/h) to
        # Knowles & Yeh (2018) nondim
        # t*sqrt(g/h)*sqrt(3*H_0*eps/4) = t*sqrt(g*h)/L_0 with
        # L_0 = h sqrt(4/(3*H_0*eps))
        # (Primes denote the nondim variables used throughout this
        # solver)
        data_arrays[iy,ix] = data_arrays[iy,ix].assign_coords(
                {'t*sqrt(g*h)/L_0' : data_arrays[iy,ix]['t*sqrt(g/h)']*\
                        np.sqrt(3*\
                        float(data_arrays[iy,ix].attrs.get('height',1))*\
                        float(data_arrays[iy,ix].attrs['eps'])/4)
                        })
        # Replace t*sqrt(g/h) with t*sqrt(g*h)/L_0 as dimensional coordinate
        data_arrays[iy,ix] = data_arrays[iy,ix].swap_dims({'t*sqrt(g/h)' :
                't*sqrt(g*h)/L_0'})
        # Remove t*sqrt(g/h) coordinate
        data_arrays[iy,ix] = data_arrays[iy,ix].drop('t*sqrt(g/h)')

    # Convert from Knowles & Yeh (2018) nondim
    # x'/sqrt(mu)*sqrt(3*H_0*eps/4) = x/L_0 with
    # L_0 = h sqrt(4/(3*H_0*eps)) to
    # x/L_0*sqrt(4/3/H_0/eps)  = x/h
    # (Primes denote the nondim variables used throughout this
    # solver)
    bathymetry_x_scale = np.sqrt(4/3/(
        float(data_arrays[iy,ix].attrs.get('height',1))*\
        float(data_arrays[0,0].attrs['eps'])))

    # Plot points, not lines
    def point_plotter(data_array, x_name, axis):
        axis.plot(data_array[x_name], data_array,'.')

    fig = plot_snapshots_template(data_arrays, norm_by_wavelength=False,
            plotter=point_plotter, plot_bathymetry=False,
            x_coordinate='x/L_0',
            ax_xlabel=r'Distance $x/L_0$',
            legend_title = r'Time'+'\n'+r'$t \sqrt{g h_0}/L_0$',
            bathymetry_x_scale=bathymetry_x_scale,
            show_inflection_points=True,
            )

    # Zoom in on wave
    ax = atleast_2d(fig.axes)
    for iy, ix in np.ndindex(ax.shape):
        ax[iy,ix].set_xlim(-25,25)

    validation_data = np.loadtxt(open(
        "FlatBottomKnowlesValidation/KnowlesYehValidationEta.csv",
        "rb"), delimiter=",")
    validation_x = np.loadtxt(open(
        "FlatBottomKnowlesValidation/KnowlesYehValidationX.csv",
        "rb"), delimiter=",")
    validation_t = np.loadtxt(open(
        "FlatBottomKnowlesValidation/KnowlesYehValidationT.csv",
        "rb"), delimiter=",")

    validation = xr.DataArray(validation_data,
            dims=['t/sec','x/m'],
            coords={'x/m':validation_x,
               't/sec':validation_t})

    # Only show times t/sec = 4.03,8.06,12.09,16.12,20.15,24.18
    times = 4.03*np.arange(start=1,stop=8)
    validation = validation.reindex({'t/sec':times},
            method='nearest')

    h0_div_by_m = 1 # initial depth in meters
    a0_div_by_m = 0.1 # initial amplitude in meters
    L0_div_by_m = h0_div_by_m*np.sqrt(4/3*h0_div_by_m/a0_div_by_m) # L0 in meters

    g_div_by_m_per_sec_sq = 9.81 # gravity in meters per second

    validation = validation.assign_coords(
            {'x/L_0':validation['x/m']/L0_div_by_m,
             't*sqrt(g*h)/L_0':
                validation['t/sec']*np.sqrt(g_div_by_m_per_sec_sq*h0_div_by_m)/L0_div_by_m
                    })

    validation = validation.swap_dims({'x/m':'x/L_0','t/sec':'t*sqrt(g*h)/L_0'})
    validation = validation.drop_vars(['x/m','t/sec'])

    ax[0,0].plot(validation['x/L_0'],validation.T, c='k')

    validation = validation.reindex_like(data_arrays[0,0],
            method='nearest')

    # Calculate error between final snapshot of my solution, Knowles'
    # solution, and the analytic solution
    k0 = np.sqrt(data_arrays[0,0].attrs.get('height',1)*\
            data_arrays[0,0].attrs['eps']/data_arrays[0,0].attrs['mu']*3/4)
    k_L_0 = k0
    c_on_sqrt_g_h = 1+\
            data_arrays[0,0].attrs['eps']*data_arrays[0,0].attrs.get('height',1)/2
    sech =1/np.cosh(k_L_0*(
        data_arrays[0,0]['x/L_0'] -
        data_arrays[0,0].attrs['initial_peak']
        -c_on_sqrt_g_h*data_arrays[0,0]['t*sqrt(g*h)/L_0']))
    analytic_solution = data_arrays[0,0].attrs.get('height',1)*\
            data_arrays[0,0].attrs['eps']*sech**2

    # Subtract last time from first time
    difference_me_analytic = data_arrays[0,0][{'t*sqrt(g*h)/L_0':-1}] - \
            analytic_solution[{'t*sqrt(g*h)/L_0':-1}]
    difference_knowles_analytic = validation[{'t*sqrt(g*h)/L_0':-1}] - \
            analytic_solution[{'t*sqrt(g*h)/L_0':-1}]
    difference_me_knowles = data_arrays[0,0][{'t*sqrt(g*h)/L_0':-1}] - \
            validation[{'t*sqrt(g*h)/L_0':-1}]

    xLen,_,dx = get_var_stats(data_arrays[0,0], var='x/L_0',
            periodic=data_arrays[0,0].attrs.get('periodic', True))

    # Take the L2 norm
    L2diff_me_analytic = \
            scipy.integrate.trapz(difference_me_analytic**2, dx=dx,
                    axis=0)/(xLen)
    L2diff_knowles_analytic = \
            scipy.integrate.trapz(difference_knowles_analytic**2, dx=dx,
                    axis=0)/(xLen)
    L2diff_me_knowles = scipy.integrate.trapz(difference_me_knowles**2,
            dx=dx, axis=0)/(xLen)

    # Normalize by the original L2 norm
    L2orig = scipy.integrate.trapz(
            analytic_solution[{'t*sqrt(g*h)/L_0':0}]**2, dx=dx,
            axis=0)/(xLen)

    L2ratio_me_analytic = np.sqrt(L2diff_me_analytic/L2orig)
    L2ratio_knowles_analytic = np.sqrt(L2diff_knowles_analytic/L2orig)
    L2ratio_me_knowles = np.sqrt(L2diff_me_knowles/L2orig)

    print('Normalized, RMS between mine and analytic solution '\
            'at final time:'+str(L2ratio_me_analytic))
    print('Normalized, RMS between Knowles and analytic solution '\
            'at final time:'+str(L2ratio_knowles_analytic))
    print('Normalized, RMS between mine and Knowles '\
            'at final time:'+str(L2ratio_me_knowles))

    ax[0,0].plot(analytic_solution['x/L_0'],analytic_solution, c='r',
            ls=':')

    maximum_me = data_arrays[0,0].max(dim='x/L_0')
    minimum_me = data_arrays[0,0].min(dim='x/L_0')
    height_me = maximum_me - minimum_me
    maximum_knowles = validation.max(dim='x/L_0')
    minimum_knowles = validation.min(dim='x/L_0')
    height_knowles = maximum_knowles - minimum_knowles
    maximum_analytic = analytic_solution.max(dim='x/L_0')
    minimum_analytic = analytic_solution.min(dim='x/L_0')
    height_analytic = maximum_analytic - minimum_analytic

    heightRatio_me_analytic = height_me[{'t*sqrt(g*h)/L_0':-1}]/\
            height_analytic[{'t*sqrt(g*h)/L_0':0}]
    heightRatio_knowles_analytic = height_knowles[{'t*sqrt(g*h)/L_0':-1}]/\
            height_analytic[{'t*sqrt(g*h)/L_0':0}]
    heightRatio_me_knowles = height_me[{'t*sqrt(g*h)/L_0':-1}]/\
            height_knowles[{'t*sqrt(g*h)/L_0':0}]
    print('One minus ratio of height (max-min) of mine to analytic solution:'+\
            str(1-heightRatio_me_analytic.values))
    print('One minus ratio of height (max-min) of Knowles to analytic solution:'+\
            str(1-heightRatio_knowles_analytic.values))
    print('One minus ratio of height (max-min) of mine to Knowles:'+\
            str(1-heightRatio_me_knowles.values))

    texplot.savefig(fig,save_prefix+'Flat-Bottom-Knowles-Validation')

def plot_flat_bottom_forced_validation(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Flat-Bottom-Forced-Validation'

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((2,1),dtype=object)

    P = float(kwargs.get('P'))
    slope = 0

    for indx_num, P_val in enumerate([P,-P]):
        filename = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type' : 'solitary', **kwargs,
                'P' : P_val, 'slope' : slope})

        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        indx = np.unravel_index(indx_num,data_arrays.shape)
        data_arrays[indx] = data_array

    fig = plot_snapshots_template(data_arrays, norm_by_wavelength=False,
            plot_bathymetry=False, adjust_ax_lims=False)

    texplot.savefig(fig,save_prefix+'Flat-Bottom-Forced-Validation')

def plot_flat_bottom_boundary_validation(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Flat-Bottom-Boundary-Validation'


    filename = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type':'solitary', 'P':0})

    # Extract data
    data_array = data_csv.load_data(filename, stack_coords=True)

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((1,1),dtype=object)
    data_arrays[0,0] = data_array

    # Plot points, not lines
    def point_plotter(data_array, x_name, axis):
        axis.plot(data_array[x_name], data_array,'.')

    fig = plot_snapshots_template(data_arrays, norm_by_wavelength=False,
            plotter=point_plotter, plot_bathymetry=False,
            adjust_ax_lims=False)

    texplot.savefig(fig,save_prefix+'Flat-Bottom-Boundary-Validation')

    # Subtract last time from first time
    difference = data_arrays[0,0][{'t*sqrt(g/h)':-1}] - \
        data_arrays[0,0][{'t*sqrt(g/h)':0}]

    xLen,_,dx = get_var_stats(data_arrays[0,0], var='x/h',
            periodic=data_arrays[0,0].attrs.get('periodic', True))

    # Take the L2 norm
    L2diff = scipy.integrate.trapz(difference**2, dx=dx, axis=0)/(xLen)

    # Normalize by the original L2 norm
    L2orig = scipy.integrate.trapz(
            data_arrays[0,0][{'t*sqrt(g/h)':0}]**2, dx=dx,
            axis=0)/(xLen)

    L2ratio = np.sqrt(L2diff/L2orig)

    print('Normalized, RMS between end and start for '\
            +'unforced solitary wave:'+str(L2ratio))

def plot_greens_law_validation(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Greens-Law-Validation'

    filename = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type':'solitary', 'P':0})

    # Extract data
    data_array = data_csv.load_data(filename, stack_coords=False)

    # Show ratio of final unforced energy to initial unforced
    # energy
    energy_change = data_array['E/E_0'][{'x/h':-1}] \
            / data_array['E/E_0'][{'x/h':0}]
    print('One minus ratio of final unforced energy to '+\
            'initial energy:'+str(1-energy_change.values))

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((1),dtype=object)
    data_arrays[0] = data_array

    ax_title = 'Green\'s Law'

    fig = plot_shape_statistics_vs_time_template(data_arrays,
            ax_title=ax_title,
            show_legend=False, plot_peak_speed=False,
            plot_max_relative_height=False, plot_peak_time=False,
            plot_peak_speed_integrated=False, plot_inflection_points=False,
            plot_fwhm=False, plot_relative_fwhm=False,
            plot_skewness=False, plot_asymmetry=False)

    ax = atleast_2d(fig.axes)
    for ix in range(ax.shape[1]):
        x = data_arrays[0]['x/h']
        eps = data_arrays[0].attrs['eps']
        H_0 = data_arrays[0].attrs.get('height',1)
        depths = xr.apply_ufunc(depth,
            x*np.sqrt(data_arrays[0].attrs['mu']),
            data_arrays[0].attrs['slope'],
            kwargs={'mu' : data_arrays[0].attrs['mu'],
                'mirror_domain_boundary' : data_arrays[0].attrs.get('mirror_domain_boundary', None),
                **({'shelf_break' :
                    data_arrays[0].attrs.get('shelf_break',
                        None)} if
                    data_arrays[0].attrs.get('shelf_break',
                        None) is not None else {}),
                **({'slope_break_param' :
                    data_arrays[0].attrs.get('slope_break_param',
                        None)} if
                    data_arrays[0].attrs.get('slope_break_param',
                        None) is not None else {}),
                **({'min_depth' :
                    data_arrays[0].attrs.get('min_depth', None)}
                    if data_arrays[0].attrs.get('min_depth',
                        None) is not None else {})
                },
            vectorize=True)

        greens = eps*H_0*depths**(-1/4)
        ax[0,ix].plot(x, greens, ':', c='r')

        xLen,_,dx = get_var_stats(data_arrays[ix],
                periodic=data_arrays[ix].attrs.get('periodic', True))
        rms_error = np.sqrt(scipy.integrate.trapz(
                    (data_arrays[ix]['max(eta)/h']-greens)**2, dx=dx,
                    axis=0)/(xLen))
        print('Normalized, RMS between mine and Green\'s: '\
                +str(rms_error))

    texplot.savefig(fig,save_prefix+'Greens-Law-Validation')

def plot_shoaling_rate_validation(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Shoaling-Rate-Validation'

    filenames = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type' : 'solitary'},
            allow_multiple_files=True)

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((1,1),dtype=object)

    data_array_list = []
    eps_val_list = []
    slope_val_list = []
    for filename in filenames:
        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=False)

        eps_val_list.append(data_array.attrs['eps'])
        slope_val_list.append(data_array.attrs['slope'])

        # We only care about the maximum height
        data_array = data_array['max(eta)/h']

        # Normalize by height at depth = 1
        data_array = data_array/data_array.sel({'depth/h':1},
            method='nearest')

        data_array_list.append(data_array)

    slope_val_unique_list = np.unique(slope_val_list)
    data_arrays_grouped_by_slope_list = []
    # Concat along eps
    for slope_val in slope_val_unique_list:
        indices = np.where(slope_val_list == slope_val)[0]
        data_arrays_matching_slope_list = [data_array_list[index] for
                index in indices]
        eps_val_matching_slope_list = [eps_val_list[index] for index in
                indices]

        data_arrays_matching_slope = xr.concat(data_arrays_matching_slope_list,
                dim=xr.DataArray(eps_val_matching_slope_list,
                name='eps', dims='eps'))
        data_arrays_grouped_by_slope_list.append(data_arrays_matching_slope)

    # Concat along slope
    data_arrays[0,0] = xr.concat(data_arrays_grouped_by_slope_list,
            dim=xr.DataArray(slope_val_unique_list, name='slope',
                dims='slope'))

    # Transpose to put P coordinate at end; this makes plotting easier
    data_arrays[0,0] = data_arrays[0,0].transpose()
    # Remove P parameter attribute
    data_arrays[0,0].attrs.pop('eps', None)
    data_arrays[0,0].attrs.pop('slope', None)

    # Interpolate
    data_arrays[0,0] = data_arrays[0,0].interpolate_na(
            'depth/h', method='linear')

    fig = plot_shoaling_rate_template(data_arrays)

    texplot.savefig(fig,save_prefix+'Shoaling-Rate-Validation')

def plot_pos_solitary(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Snapshots'

    filename = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type' : 'solitary', **kwargs})

    # Extract data
    data_array = data_csv.load_data(filename, stack_coords=True)

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((1,1),dtype=object)
    data_arrays[0,0] = data_array

    fig = plot_snapshots_template(data_arrays, norm_by_wavelength=False,
            show_inflection_points=True)

    texplot.savefig(fig,save_prefix+'Snapshots')

def plot_neg_solitary(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Snapshots'

    kwargs['P'] = -kwargs['P']
    filename = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type' : 'solitary', **kwargs})

    # Extract data
    data_array = data_csv.load_data(filename, stack_coords=True)

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((1,1),dtype=object)
    data_arrays[0,0] = data_array

    fig = plot_snapshots_template(data_arrays, norm_by_wavelength=False,
            show_inflection_points=True)

    texplot.savefig(fig,save_prefix+'Snapshots-Negative')

def plot_pos_neg_solitary(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Snapshots'

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((2,1),dtype=object)

    P = float(kwargs.get('P'))

    for indx_num, P_val in enumerate([P,-P]):
        filename = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type' : 'solitary', **kwargs,
                'P' : P_val})

        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        indx = np.unravel_index(indx_num,data_arrays.shape)
        data_arrays[indx] = data_array

    fig = plot_snapshots_template(data_arrays, norm_by_wavelength=False,
            show_inflection_points=True)

    texplot.savefig(fig,save_prefix+'Snapshots-Positive-Negative')

def plot_pos_neg_solitary_production(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Snapshots'

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((3,2),dtype=object)
    y_pb_arrays = np.empty((3,2),dtype=object)
    width_arrays = np.empty((3,2),dtype=object)

    P = float(kwargs.get('P'))
    Ps = np.array([[P,0,-P],[P/2,0,-P/2]])
    Ps = np.array([[P,P/2],[0,0],[-P,-P/2]])
    betas = [kwargs['slope'], 0.025]

    for ix, beta_val in enumerate(betas):
        for iy, P_val in enumerate(Ps[:,ix]):
            filename = data_csv.find_filenames(load_prefix, filename_base,
                parameters={'wave_type' : 'solitary', **kwargs,
                    'P' : P_val, 'slope' : betas[ix]})

            # Extract data
            data_array = data_csv.load_data(filename, stack_coords=True)

            data_arrays[iy,ix] = data_array

            # Did we calculate water velocities?
            try:
                velocity_filename = data_csv.find_filenames(load_prefix,
                        'Water-Velocities', parameters=data_array.attrs)
            except:
                # There were no velocity filenames
                continue
            else:
                # There was a velocity filenames

                # Extract data
                velocity_array = data_csv.load_data(velocity_filename, stack_coords=True)

                # Determine where on the wave the pre-breaking condition is met;
                # note that these final snapshots were chosen so that max(Froude) on
                # the wave was the pre-breaking criterion, so we only need to find
                # the location of the Froude maximum. And since Froude(x) is
                # proportional to u(x), we can just find the maximum of the water
                # velocity
                break_locations = velocity_array.idxmax(dim='x/h')
                # If a given condition never reaches breaking_slope, it will return
                # the first index; so replace these occurrences with np.nan
                break_locations = break_locations.where(break_locations !=
                        velocity_array['x/h'][0], np.nan)

                y_pb_arrays[iy,ix] = data_array.sel({'x/h':break_locations})

                # Calculate the wave width
                maximum = data_array.max(dim='x/h')
                maximum_coord = interpolated_peak_coords(data_array, num_peaks=1,
                        dim_to_search='x/h', periodic=data_array.attrs.get('periodic', True))

                half_max = maximum/2

                profile_less_half_max = -np.abs(data_array - half_max)

                # Find the coordinates where the profile is at half_max
                half_max_coords = interpolated_peak_coords(profile_less_half_max,
                        dim_to_search='x/h', periodic=data_array.attrs.get('periodic', True))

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

                depths = xr.apply_ufunc(depth,
                    break_locations*np.sqrt(data_array.attrs['mu']),
                    beta_val,
                    kwargs={'mu' : data_array.attrs['mu'],
                        'mirror_domain_boundary' : \
                                data_array.attrs.get('mirror_domain_boundary', None),
                        **({'shelf_break' :
                            data_array.attrs.get('shelf_break',
                                None)} if
                            data_array.attrs.get('shelf_break',
                                None) is not None else {}),
                        **({'slope_break_param' :
                            data_array.attrs.get('slope_break_param',
                                None)} if
                            data_array.attrs.get('slope_break_param',
                                None) is not None else {}),
                        **({'min_depth' :
                            data_array.attrs.get('min_depth', None)}
                            if data_array.attrs.get('min_depth',
                                None) is not None else {})
                        },
                    vectorize=True)

                width_arrays[iy,ix] = (half_max_coord_right -
                        half_max_coord_left)/depths

    label_padding_horz = np.zeros(data_arrays.shape)
    label_padding_horz[:,0] = 0.3
    label_padding_horz[:,1:] = 0.12

    subplot_adjust_params = {'left' : 0.15, 'right' : 0.99,
            'wspace' : 0.15}

    ax_title = np.array([[r'Onshore Wind $P>0$',r'Onshore Wind $P>0$'],
        [r'Unforced $P=0$',r'Unforced $P=0$'],
        [r'Offshore Wind $P<0$',r'Offshore Wind $P<0$']])

    fig = plot_snapshots_template(data_arrays, norm_by_wavelength=False,
            ax_title=ax_title, show_title=True,
            show_inflection_points=False,
            axes_single_col=False, label_padding_horz=label_padding_horz,
            subplot_adjust_params=subplot_adjust_params,
            show_legend=False, sort_lines=False,
            wind_arrows=False, sharex='col')

    figsize = fig.get_size_inches()
    fig.set_size_inches(np.array([figsize[0],0.9*figsize[0]]))

    ax = atleast_2d(fig.axes).reshape((data_arrays.shape[0]+1,
        data_arrays.shape[1]))
    for iy,ix in np.ndindex(ax.shape):
        ax[0,ix].set_xlim(left=-10, right=30)

        if iy != ax.shape[0]-1:
            # Mark y_pb
            ax[iy,ix].plot(y_pb_arrays[iy,ix]['x/h'],
                    y_pb_arrays[iy,ix], 'x')

    # Print x_pb
    for ix,iy in np.ndindex(ax.T.shape):
        if iy != ax.shape[0]-1:
            print('x_pb/h_0 for P='+str(Ps[iy,ix])+ \
                  ', beta='+str(betas[ix])+': ' \
                +str(y_pb_arrays[iy,ix]['x/h'].values))

    # Print width
    for ix,iy in np.ndindex(ax.T.shape):
        if iy != ax.shape[0]-1:
            print('L_W/h(x) for P='+str(Ps[iy,ix])+ \
                ', beta='+str(betas[ix])+': ' \
                +str(width_arrays[iy,ix].values))

    texplot.savefig(fig,save_prefix+'Snapshots-Positive-Negative-Production')

def plot_pos_neg_solitary_falk(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Snapshots'

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((2,1),dtype=object)

    P = 0.025
    eps = 0.2
    slope = 0.01

    for indx_num, P_val in enumerate([P,-P]):
        filename = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type' : 'solitary', **kwargs,
                'P' : P_val, 'eps' : eps, 'slope' : slope})

        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        indx = np.unravel_index(indx_num,data_arrays.shape)
        data_arrays[indx] = data_array

    ax_title=np.array([[r'$P /(\rho_w g L_0 \epsilon_0) = {P}$'],
        [r'$P /(\rho_w g L_0 \epsilon_0) = {P}$']])

    fig = plot_snapshots_template(data_arrays, norm_by_wavelength=False,
            ax_title=ax_title, show_inflection_points=False,
            plot_bathymetry=True)

    ax = atleast_2d(fig.axes)
    import matplotlib.ticker as pltticker
    loc = pltticker.FixedLocator([-0.2,-0.4,-0.6,-0.8,-1])
    for ix in np.ndindex(ax.shape[1]):
        ax[-1,ix].item().set_ylim(top=0)
        ax[-1,ix].item().yaxis.set_major_locator(loc)

    texplot.savefig(fig,save_prefix+'Snapshots-Positive-Negative-Falk')

def plot_pos_neg_solitary_slope_velocity(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Snapshots'

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((3,2),dtype=object)
    ax_ylabel = np.empty((3,2), dtype=object)
    c_arrays = np.empty((1,2), dtype=object)
    y_pb_arrays = np.empty((1,2),dtype=object)
    slope_max_arrays = np.empty((1,2),dtype=object)
    u_max_arrays = np.empty((1,2),dtype=object)

    P = float(kwargs.get('P'))

    for indx_num, P_val in enumerate([P,-P]):
        filename = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type' : 'solitary', **kwargs,
                'P' : P_val})

        ax_ylabel_list = []
        data_array_list = []

        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        # Append additional parameters
        data_array.attrs['L_0/h_0'] = np.sqrt(2/3/data_array.attrs['eps'])
        if data_array.attrs.get('slope',0)  == 0:
            data_array.attrs['L_beach/h_0'] = np.inf
        else:
            data_array.attrs['L_beach/h_0'] = 1/data_array.attrs['slope']

        data_array_list.append(data_array)

        ax_ylabel_list.append('Wave'+'\n'+r'profile $\eta / h_0$')

        # Did we calculate slopes?
        try:
            slope_filename = data_csv.find_filenames(load_prefix,
                    'Slopes', parameters=data_array.attrs)
        except:
            # There were no slope filenames
            pass
        else:
            # There was a slope filenames

            # Extract data
            slope_array = data_csv.load_data(slope_filename, stack_coords=True)

            # Append additional parameters
            slope_array.attrs['L_0/h_0'] = np.sqrt(2/3/slope_array.attrs['eps'])
            if slope_array.attrs.get('slope',0)  == 0:
                slope_array.attrs['L_beach/h_0'] = np.inf
            else:
                slope_array.attrs['L_beach/h_0'] = 1/slope_array.attrs['slope']

            # Append y-label
            ax_ylabel_list.append(r'Wave'+'\n'+r'slope $\partial \eta/ \partial x$')

            data_array_list.append(slope_array)

            # Save slope maximums
            slope_max_coords = np.fabs(slope_array).idxmax(dim='x/h')
            slope_max_arrays[0,indx_num] = slope_array.sel({'x/h':slope_max_coords})

        # Did we calculate water velocities?
        try:
            velocity_filename = data_csv.find_filenames(load_prefix,
                    'Water-Velocities', parameters=data_array.attrs)
        except:
            # There were no velocity filenames
            pass
        else:
            # There was a velocity filenames

            # Extract data
            velocity_array = data_csv.load_data(velocity_filename, stack_coords=True)

            # Append additional parameters
            velocity_array.attrs['L_0/h_0'] = np.sqrt(2/3/velocity_array.attrs['eps'])
            if velocity_array.attrs.get('velocity',0)  == 0:
                velocity_array.attrs['L_beach/h_0'] = np.inf
            else:
                velocity_array.attrs['L_beach/h_0'] = 1/velocity_array.attrs['velocity']

            # Determine where on the wave the pre-breaking condition is met;
            # note that these final snapshots were chosen so that max(Froude) on
            # the wave was the pre-breaking criterion, so we only need to find
            # the location of the Froude maximum. And since Froude(x) is
            # proportional to u(x), we can just find the maximum of the water
            # velocity
            break_locations = velocity_array.idxmax(dim='x/h')
            # If a given condition never reaches breaking_slope, it will return
            # the first index; so replace these occurrences with np.nan
            break_locations = break_locations.where(break_locations !=
                    velocity_array['x/h'][0], np.nan)

            y_pb_arrays[0,indx_num] = data_array.sel({'x/h':break_locations})

            # Append y-label
            ax_ylabel_list.append(r'Wave velocity'+'\n'+r'profile $u/\sqrt{{g h_0}}$')

            # Save u maximums
            u_max_coords = velocity_array.idxmax(dim='x/h')
            u_max_arrays[0,indx_num] = velocity_array.sel({'x/h':u_max_coords})

            # Add phase speed
            # Did we calculate maximum?
            try:
                statistics_filename = data_csv.find_filenames(load_prefix,
                        'Shape-Statistics', parameters=data_array.attrs)
            except:
                # There were no statistics filenames
                pass
            else:
                # Extract data
                statistics = data_csv.load_data(statistics_filename, stack_coords=False)

                # There was a statistics filenames
                heights = statistics['max(eta)/h']

                depths = xr.apply_ufunc(depth,
                    data_array['x/h']*np.sqrt(data_array.attrs['mu']),
                    data_array.attrs['slope'],
                    kwargs={'mu' : data_array.attrs['mu'],
                        'mirror_domain_boundary' : data_array.attrs.get('mirror_domain_boundary', None),
                        **({'shelf_break' :
                            data_array.attrs.get('shelf_break',
                                None)} if
                            data_array.attrs.get('shelf_break',
                                None) is not None else {}),
                        **({'slope_break_param' :
                            data_array.attrs.get('slope_break_param',
                                None)} if
                            data_array.attrs.get('slope_break_param',
                                None) is not None else {}),
                        **({'min_depth' :
                            data_array.attrs.get('min_depth', None)}
                            if data_array.attrs.get('min_depth',
                                None) is not None else {})
                        },
                    vectorize=True)

                c = np.sqrt(depths+heights)
                c = c.reindex_like(data_array)
                c_arrays[0,indx_num] = c

            data_array_list.append(velocity_array)

        # Arrange data and parameters into 2d array for plotting
        for iy,_ in enumerate(data_array_list):
            data_arrays[iy,indx_num] = data_array_list[iy]
            ax_ylabel[iy,indx_num] = ax_ylabel_list[iy]

    # Only use the leftmost ax_ylabels
    ax_ylabel[:,1:] = ''

    label_padding_horz = np.zeros(data_arrays.shape)
    label_padding_horz[:,0] = 0.3
    label_padding_horz[:,1:] = 0.12

    subplot_adjust_params = {'left' : 0.15, 'right' : 0.99,
            'wspace' : 0.15}

    ax_title = np.array([[r'Onshore Wind $P>0$',r'Offshore Wind $P<0$'], ['',''], ['','']])

    # Redefine time so t=0 at first snapshot
    initial_time = data_arrays[0,0]['t*sqrt(g/h)'][0]
    for iy,ix in np.ndindex(data_arrays.shape):
        data_arrays[iy,ix] = data_arrays[iy,ix].assign_coords(
                {'t*sqrt(g/h)' : data_arrays[iy,ix]['t*sqrt(g/h)'] -
                    initial_time})

    fig = plot_snapshots_template(data_arrays, norm_by_wavelength=False,
            ax_title=ax_title, show_title=True,
            all_sharey=False, ax_ylabel=ax_ylabel,
            wind_arrows=False, axes_single_col=False,
            label_padding_horz=label_padding_horz,
            subplot_adjust_params=subplot_adjust_params,
            show_legend=False, sort_lines=False)

    figsize = fig.get_size_inches()
    fig.set_size_inches(np.array([figsize[0],0.9*figsize[0]]))

    ax = atleast_2d(fig.axes).reshape((data_arrays.shape[0]+1,
        data_arrays.shape[1]))
    for iy,ix in np.ndindex(ax.shape):
        ax[0,ix].set_xlim(left=-10, right=30)

    for ix in range(ax.shape[1]):
        breaking_froude = data_arrays[0,ix].attrs['breaking_froude']
        # Add speed line
        ax[-2,ix].plot(data_arrays[0,ix]['x/h'],
                c_arrays[0,ix]*breaking_froude, c='r')

        # Mark y_pb
        ax[0,ix].plot(y_pb_arrays[0,ix]['x/h'], y_pb_arrays[0,ix], 'x')
        # Mark max(abs(d(eta)/dx))
        ax[1,ix].plot(slope_max_arrays[0,ix]['x/h'], slope_max_arrays[0,ix], 's')
        # Mark max(u)
        ax[2,ix].plot(u_max_arrays[0,ix]['x/h'], u_max_arrays[0,ix], 'v')

        # Add legend
        lines = ax[0,ix].get_lines()
        title = r'Time'+'\n'+r'$t \sqrt{g / h_0}$'
        bbox_to_anchor = [(0.155,0.12), (0.605,0.12)][ix]
        legend = fig.legend(lines,
                round_sig_figs(data_arrays[0,ix].coords['t*sqrt(g/h)']),
                title=title, loc='lower left',
                bbox_to_anchor=bbox_to_anchor)

        # Set alignment in case provided legend_title is multilined
        legend.get_title().set_multialignment('center')

    print('Percent change from offshore to onshore: height: '+\
            str(((data_arrays[0,1][{'t*sqrt(g/h)':-1}].max()-
                data_arrays[0,0][{'t*sqrt(g/h)':-1}].max())/
                data_arrays[0,0][{'t*sqrt(g/h)':-1}].max()).values))
    print('Percent change from offshore to onshore: front slope: '+\
            str(((np.fabs(data_arrays[1,1][{'t*sqrt(g/h)':-1}]).max()-
                np.fabs(data_arrays[1,0][{'t*sqrt(g/h)':-1}]).max())/
                np.fabs(data_arrays[1,0][{'t*sqrt(g/h)':-1}]).max()).values))
    print('Percent change from offshore to onshore: rear_slope: '+\
            str(((data_arrays[1,1][{'t*sqrt(g/h)':-1}].max()-
                data_arrays[1,0][{'t*sqrt(g/h)':-1}].max())/
                data_arrays[1,0][{'t*sqrt(g/h)':-1}].max()).values))

    texplot.savefig(fig,save_prefix+'Snapshots-Positive-Negative-Slope-Velocity')

def plot_locations_solitary_production(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Snapshot-Locations'

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((3,1),dtype=object)

    P = float(kwargs.get('P'))

    for indx_num, P_val in enumerate([P,0,-P]):
        filename = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type' : 'solitary', **kwargs,
                'P' : P_val})

        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        indx = np.unravel_index(indx_num,data_arrays.shape)
        data_arrays[indx] = data_array

    ax_title=np.array([[r'$P /(\rho_w g L_0 \epsilon_0) = {P}$'],
        [r'$P /(\rho_w g L_0 \epsilon_0) = {P}$'],
        [r'$P /(\rho_w g L_0 \epsilon_0) = {P}$']])

    sup_title = r'Post-Pre-Breaking $\beta={slope}$'.format(**data_arrays[0,0].attrs)

    fig = plot_locations_template(data_arrays, norm_by_wavelength=False,
            ax_title=ax_title,show_title=True,suptitle=sup_title)

    # Zoom in on wave
    for ax in fig.axes:
        ax.set_xlim(left=50)

    texplot.savefig(fig,save_prefix+'Snapshot-Locations-Production')

def plot_locations_solitary_production_wind(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Snapshot-Locations'

    # Remove 'P' parameter
    kwargs.pop('P', None)

    filenames = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type' : 'solitary', **kwargs},
            allow_multiple_files=True)

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((1,2),dtype=object)

    data_array_list = []
    P_val_list = []
    for filename in filenames:
        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        if not data_array.attrs.get('prebreaking',False):
            # Don't add to the array if it hasn't broken
            continue

        P_val_list.append(data_array.attrs['P'])

        # Take last x position
        data_array = data_array.sel({'x/h':data_array.coords['x/h'].max()})
        data_array = data_array.drop('x/h')

        data_array_list.append(data_array)

    # Concat along P
    data_arrays[0,0] = xr.concat(data_array_list,
            dim=xr.DataArray(P_val_list, name='P', dims='P'))

    # Remove P parameter attribute
    data_arrays[0,0].attrs.pop('P', None)

    # Interpolate
    data_arrays[0,0] = data_arrays[0,0].interpolate_na('t*sqrt(g/h)',
            method='linear')

    # Change legend from P to U
    rho_a_on_rho_w = 1.225e-3
    mu_0 = data_arrays[0,0].attrs['mu']
    x_on_h0 = data_arrays[0,0].attrs['x/h']
    h_on_h_0 = xr.apply_ufunc(depth,
                        x_on_h0*np.sqrt(data_arrays[0,0].attrs['mu']),
                        kwargs={
                        'slope' : data_arrays[0,0].attrs['slope'],
                        'mu' : data_arrays[0,0].attrs['mu'],
                        'mirror_domain_boundary' :
                            data_arrays[0,0].attrs.get('mirror_domain_boundary', None),
                        **({'shelf_break' :
                            data_arrays[0,0].attrs.get('shelf_break',
                                None)} if
                            data_arrays[0,0].attrs.get('shelf_break',
                                None) is not None else {}),
                        **({'slope_break_param' :
                            data_arrays[0,0].attrs.get('slope_break_param',
                                None)} if
                            data_arrays[0,0].attrs.get('slope_break_param',
                                None) is not None else {}),
                        **({'min_depth' :
                            data_arrays[0,0].attrs.get('min_depth', None)}
                            if data_arrays[0,0].attrs.get('min_depth',
                                None) is not None else {})
                        },
                        vectorize=True)
    eps_on_eps_0 = data_arrays[0,0].max(dim='t*sqrt(g/h)')/h_on_h_0/\
            (data_arrays[0,0].attrs['eps']*data_arrays[0,0].attrs.get('height',1))
    mu = mu_0*eps_on_eps_0

    U_on_c = (1+np.sqrt(1/5*np.abs(data_arrays[0,0]['P'])\
                    /rho_a_on_rho_w*2/4.91/np.sqrt(mu_0)/eps_on_eps_0/h_on_h_0)\
                    *np.sign(data_arrays[0,0]['P']))/np.sqrt(h_on_h_0)

    data_arrays[0,0] = data_arrays[0,0].assign_coords({'U/c': U_on_c})
    data_arrays[0,0] = data_arrays[0,0] .swap_dims({'P':'U/c'})
    data_arrays[0,0] = data_arrays[0,0] .drop_vars(['P'])

    # Multiply horizontal coordinate by h_star/H_{U=0}
    wave_height = data_arrays[0,0].max('t*sqrt(g/h)')-data_arrays[0,0].min('t*sqrt(g/h)')
    h0_on_H_U0 = 1/wave_height.interp({'U/c':0}).values
    h0_on_L_U0 = 2/np.sqrt(3*h0_on_H_U0)
    hstar_on_h_0 = xr.apply_ufunc(depth,
                data_arrays[0,0].attrs['x/h']\
                *np.sqrt(data_arrays[0,0].attrs['mu']),
                kwargs={'slope' : data_arrays[0,0].attrs['slope'],
                'mu' : data_arrays[0,0].attrs['mu'],
                'mirror_domain_boundary' :
                    data_arrays[0,0].attrs.get('mirror_domain_boundary', None),
                **({'shelf_break' :
                    data_arrays[0,0].attrs.get('shelf_break',
                        None)} if
                    data_arrays[0,0].attrs.get('shelf_break',
                        None) is not None else {}),
                **({'slope_break_param' :
                    data_arrays[0,0].attrs.get('slope_break_param',
                        None)} if
                    data_arrays[0,0].attrs.get('slope_break_param',
                        None) is not None else {}),
                **({'min_depth' :
                    data_arrays[0,0].attrs.get('min_depth', None)}
                    if data_arrays[0,0].attrs.get('min_depth',
                        None) is not None else {})
                })

    data_arrays[0,0] = data_arrays[0,0].assign_coords({'t*sqrt(g*h_star)/L_U0':
        data_arrays[0,0]['t*sqrt(g/h)']*h0_on_L_U0*np.sqrt(h_on_h_0)})
    data_arrays[0,0] = data_arrays[0,0].swap_dims({'t*sqrt(g/h)':'t*sqrt(g*h_star)/L_U0'})
    data_arrays[0,0] = data_arrays[0,0].drop('t*sqrt(g/h)')

    # Normalize by no_wind height
    attrs = data_arrays[0,0].attrs
    data_arrays[0,0] = data_arrays[0,0]*h0_on_H_U0
    data_arrays[0,0].attrs = attrs

    # Find the temporal peak
    temporal_peak = interpolated_peak_coords(
            data_arrays[0,0], num_peaks=1,
            dim_to_search='t*sqrt(g*h_star)/L_U0', periodic=False)

    # Calculate time when wave profile crosses eta/H_no_wind = 0.25
    # (before the temporal peak)
    profile_pre_peak = data_arrays[0,0].where(
            data_arrays[0,0]['t*sqrt(g*h_star)/L_U0'] < temporal_peak)
    eta_on_H_no_wind_align = 0.25
    time_height = interpolated_peak_coords(
            -(profile_pre_peak - eta_on_H_no_wind_align)**2,
            num_peaks=1, dim_to_search='t*sqrt(g*h_star)/L_U0', periodic=False)

    # Align arrays at time_height
    data_arrays[0,0] = data_arrays[0,0].groupby('U/c').map(lambda x :
            x.assign_coords({'(t-t_height)*sqrt(g*h_star)/L_U0':
                x['t*sqrt(g*h_star)/L_U0'] - time_height.sel({'U/c':x['U/c']}).values}).swap_dims(
                    {'t*sqrt(g*h_star)/L_U0':'(t-t_height)*sqrt(g*h_star)/L_U0'}).drop('t*sqrt(g*h_star)/L_U0'))

    # Interpolate coordinates
    data_arrays[0,0] = data_arrays[0,0].interpolate_na('(t-t_height)*sqrt(g*h_star)/L_U0')

    # Only keep strongest offshore, strongest onshore, and no-wind
    # condition
    wind_speeds = [data_arrays[0,0]['U/c'].min(),
            data_arrays[0,0]['U/c'].sortby('U/c').sel({'U/c':0},method='nearest'),
            data_arrays[0,0]['U/c'].max()]
    data_arrays[0,0] = data_arrays[0,0].sel({'U/c':wind_speeds})

    # Round legend manually
    data_arrays[0,0]['U/c'] = xr.where( \
            np.abs(data_arrays[0,0]['U/c']) >= 1, \
            round_sig_figs(data_arrays[0,0]['U/c'],1).astype(int).astype(str), \
            data_arrays[0,0]['U/c'].round(1).astype(str))

    # Copy data_arrays[0,0] to data_arrays[0,1] but leave it in
    # data_arrays[0,0] for plot_multiplot_template before we overwrite
    # data_arrays[0,0] with FV2005 data
    data_arrays[0,1] = data_arrays[0,0]

    x_coordinate = '(t-t_height)*sqrt(g*h_star)/L_U0'

    color_class = 'cyclic'

    ax_xlabel = ''
    ax_ylabel = r'$\eta/H^*_u$'

    legend_title = r'Wind speed'+'\n'+r'$U/\sqrt{gh^*}$'
    legend_loc = 'upper right'
    bbox_to_anchor_legend=(0.985,0.96)

    subplot_adjust_params = {'wspace' : 0.15, 'bottom' : 0.2,
            'right' : None}

    label_padding_horz = np.zeros(data_arrays.shape)
    label_padding_horz[:,0] = 0.1
    label_padding_horz[:,1:] = 0.1

    label_padding_vert = np.zeros(data_arrays.shape)
    label_padding_vert[:,0] = -0.05
    label_padding_vert[:,1:] = -0.05

    fig = plot_locations_template(data_arrays, norm_by_wavelength=False,
            x_coordinate=x_coordinate, legend_title=legend_title,
            legend_loc=legend_loc, round_legend=False,
            bbox_to_anchor_legend=bbox_to_anchor_legend,
            label_plots=False,
            ax_xlabel=ax_xlabel, ax_ylabel=ax_ylabel,
            axes_single_col=False, sharex='col',
            subplot_adjust_params=subplot_adjust_params,
            color_class='cyclic')

    fig.supxlabel(r'Relative time difference $\Delta t / \tau^*$',
            fontsize=None)

    # Import Feddersen and Veron 2005 data
    fv_data_unforced_raw = sp.io.loadmat('./FeddersenVeronCode/Rm19.mat')['Rm19']
    fv_data_onshore_raw = sp.io.loadmat('./FeddersenVeronCode/Rm21.mat')['Rm21']

    # Reshape into correct format
    fv_data_unforced = np.reshape(fv_data_unforced_raw[0:65000],
            [250,260], order='F')
    fv_data_onshore = np.reshape(fv_data_onshore_raw[0:65000],
            [250,260], order='F')

    # Generate times
    fv_time = np.arange(0,249+1)/200

    # Assemble into xarrays
    fv_data_unforced = xr.DataArray(fv_data_unforced, dims=['t/sec','x/cm'],
            coords={'t/sec': fv_time})
    fv_data_onshore = xr.DataArray(fv_data_onshore, dims=['t/sec','x/cm'],
            coords={'t/sec': fv_time})

    # Take spatial mean
    fv_data_unforced = fv_data_unforced.mean('x/cm')
    fv_data_onshore = fv_data_onshore.mean('x/cm')

    # Remove mean
    fv_data_unforced = fv_data_unforced - fv_data_unforced.mean('t/sec')
    fv_data_onshore = fv_data_onshore - fv_data_onshore.mean('t/sec')

    # Circularly shift
    fv_data_unforced = fv_data_unforced.roll({'t/sec':100-fv_data_unforced.argmax().values})
    fv_data_onshore = fv_data_onshore.roll({'t/sec':100-fv_data_onshore.argmax().values})

    # Convert units
    h0_div_by_m = 0.37 # depth in meters where waves begin shoaling
    hstar_div_by_m = 0.23 # depth in meters where measurement is taken
    g_div_by_m_per_sec_sq = 9.81 # gravity in meters per second
    cm_div_by_m = 1/100 # centimeters in meters

    fv_data_unforced = fv_data_unforced.assign_coords(
            {'t*sqrt(g/h)': fv_data_unforced['t/sec']*np.sqrt(g_div_by_m_per_sec_sq/h0_div_by_m)})
    fv_data_onshore = fv_data_onshore.assign_coords(
            {'t*sqrt(g/h)': fv_data_onshore['t/sec']*np.sqrt(g_div_by_m_per_sec_sq/h0_div_by_m)})

    fv_data_unforced = fv_data_unforced.swap_dims({'t/sec':'t*sqrt(g/h)'})
    fv_data_onshore= fv_data_onshore.swap_dims({'t/sec':'t*sqrt(g/h)'})
    fv_data_unforced = fv_data_unforced.drop_vars(['t/sec'])
    fv_data_onshore = fv_data_onshore.drop_vars(['t/sec'])

    # Convert height from cm to units of h0
    fv_data_unforced = fv_data_unforced*cm_div_by_m/h0_div_by_m
    fv_data_onshore = fv_data_onshore*cm_div_by_m/h0_div_by_m

    # Vertically offset so trough is at z=0
    fv_data_unforced = fv_data_unforced-fv_data_unforced.min()
    fv_data_onshore = fv_data_onshore-fv_data_onshore.min()

    # Multiply horizontal coordinate by h_0/L_{U=0}
    fv_h0_on_H_U0 = 1/(fv_data_unforced.max('t*sqrt(g/h)')-fv_data_unforced.min('t*sqrt(g/h)'))
    fv_h0_on_L_U0 = 2/np.sqrt(3*fv_h0_on_H_U0)
    fv_hstar_on_h_0 = hstar_div_by_m/h0_div_by_m

    fv_data_unforced = fv_data_unforced.assign_coords({'t*sqrt(g*h_star)/L_U0':
        fv_data_unforced['t*sqrt(g/h)']*fv_h0_on_L_U0*np.sqrt(fv_hstar_on_h_0)})
    fv_data_onshore = fv_data_onshore.assign_coords({'t*sqrt(g*h_star)/L_U0':
        fv_data_onshore['t*sqrt(g/h)']*fv_h0_on_L_U0*np.sqrt(fv_hstar_on_h_0)})
    fv_data_unforced = fv_data_unforced.swap_dims({'t*sqrt(g/h)':'t*sqrt(g*h_star)/L_U0'})
    fv_data_onshore = fv_data_onshore.swap_dims({'t*sqrt(g/h)':'t*sqrt(g*h_star)/L_U0'})
    fv_data_unforced = fv_data_unforced.drop('t*sqrt(g/h)')
    fv_data_onshore = fv_data_onshore.drop('t*sqrt(g/h)')

    # Normalize by height of no-wind wave
    fv_data_unforced = fv_data_unforced*fv_h0_on_H_U0
    fv_data_onshore = fv_data_onshore*fv_h0_on_H_U0

    # Find the temporal peak
    temporal_peak_unforced = interpolated_peak_coords(
            fv_data_unforced, num_peaks=1,
            dim_to_search='t*sqrt(g*h_star)/L_U0', periodic=False)
    temporal_peak_onshore = interpolated_peak_coords(
            fv_data_onshore, num_peaks=1,
            dim_to_search='t*sqrt(g*h_star)/L_U0', periodic=False)

    # Calculate time when wave profile crosses eta/H_no_wind = 0.25
    # (before the temporal peak)
    profile_pre_peak_unforced = fv_data_unforced.where(
            fv_data_unforced['t*sqrt(g*h_star)/L_U0'] < temporal_peak_unforced)
    profile_pre_peak_onshore = fv_data_onshore.where(
            fv_data_onshore['t*sqrt(g*h_star)/L_U0'] < temporal_peak_onshore)
    eta_on_H_no_wind_align = 0.25
    time_height_unforced = interpolated_peak_coords(
            -(profile_pre_peak_unforced - eta_on_H_no_wind_align)**2,
            num_peaks=1, dim_to_search='t*sqrt(g*h_star)/L_U0', periodic=False)
    time_height_onshore = interpolated_peak_coords(
            -(profile_pre_peak_onshore - eta_on_H_no_wind_align)**2,
            num_peaks=1, dim_to_search='t*sqrt(g*h_star)/L_U0', periodic=False)

    # Align arrays at time_height
    fv_data_unforced = fv_data_unforced.assign_coords({'(t-t_height)*sqrt(g*h_star)/L_U0':
        fv_data_unforced['t*sqrt(g*h_star)/L_U0'] -
        time_height_unforced}).swap_dims({'t*sqrt(g*h_star)/L_U0':
            '(t-t_height)*sqrt(g*h_star)/L_U0'}).drop('t*sqrt(g*h_star)/L_U0')
    fv_data_onshore = fv_data_onshore.assign_coords({'(t-t_height)*sqrt(g*h_star)/L_U0':
        fv_data_onshore['t*sqrt(g*h_star)/L_U0'] -
        time_height_onshore}).swap_dims({'t*sqrt(g*h_star)/L_U0':
            '(t-t_height)*sqrt(g*h_star)/L_U0'}).drop('t*sqrt(g*h_star)/L_U0')

    # Interpolate coordinates
    fv_data_unforced = fv_data_unforced.interpolate_na('(t-t_height)*sqrt(g*h_star)/L_U0')
    fv_data_onshore = fv_data_onshore.interpolate_na('(t-t_height)*sqrt(g*h_star)/L_U0')

    # Clear axes
    ax = atleast_2d(fig.axes)
    ax[0,0].clear()

    # Re-label plots after clearing the axis
    ax[0,0].set_ylabel(ax_ylabel)
    label_subplots(ax, label_padding_horz=label_padding_horz.T,
            label_padding_vert=label_padding_vert.T)

    ax[0,0].plot(fv_data_unforced['(t-t_height)*sqrt(g*h_star)/L_U0'], fv_data_unforced,
            c='k', linestyle='solid', label=0)
    ax[0,0].plot(fv_data_onshore['(t-t_height)*sqrt(g*h_star)/L_U0'], fv_data_onshore,
            c='k', linestyle='dashed', label=6)

    # Zoom in on wave
    for iy,ix in np.ndindex(ax.shape):
        ax[iy,ix].set_xlim(left=-0.5,right=2.5)
        ax[iy,ix].grid()

    legend_title = r'Wind speed'+'\n'+r'$U/c$'
    bbox_to_anchor_legend=(0.505,0.96)
    leg = fig.legend(title=legend_title,
            bbox_to_anchor=bbox_to_anchor_legend, loc='upper right')
    leg.get_title().set_multialignment('center')

    texplot.savefig(fig,save_prefix+'Snapshot-Locations-Production-Wind-Comparison')

    # Define additional FV2005 parameters for reference
    fv_epsilon_0 = 0.28 # H_0/h_0 at location I (the foot of the beach slope)
    fv_kh_0 = 1.2 # 2*pi*h_0/lambda_0
    fv_mu_0 = (fv_kh_0/(2*np.pi))**2 # mu = (h_0/L_0)^2 = (2*pi*kh_0)^2
    fv_beta = 1/8 # beach slope
    fv_h_on_h_0 = 0.23/0.37 # ratio of depths at locations I and II (where measurement occurs)
    fv_U_on_c_onshore = 6

    print('My parameters: eps_0='+str(data_arrays[0,0].attrs['eps'])+\
            ', mu_0='+str(data_arrays[0,0].attrs['mu'])+\
            ', beta='+str(data_arrays[0,0].attrs['slope'])+\
            ', h/h_0='+str(h_on_h_0))
    print('FV2005 parameters: eps_0='+str(fv_epsilon_0)+', mu_0='+str(fv_mu_0)+\
            ', beta='+str(fv_beta)+', h/h_0='+str(fv_h_on_h_0)+
            ', U/c=0 and +'+str(fv_U_on_c_onshore)+' (onshore)')

def plot_pos_neg_solitary_terms(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Terms'

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((2,2),dtype=object)

    P = float(kwargs.get('P'))

    for indx_num, P_val in enumerate([P,-P]):
        filename = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type' : 'solitary', **kwargs,
                'P' : P_val})

        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=False,
                coord_names=['x/h','t*sqrt(g/h)'])
        data_array = data_array.squeeze(dim='t*sqrt(g/h)')

        indx = np.unravel_index(indx_num,data_arrays.shape)
        data_arrays[indx] = data_array

        xLen,_,dx = get_var_stats(data_arrays[indx],
                periodic=data_array.attrs.get('periodic', True))

        print('RMS for P='+str(P_val)+' of term:')
        minRMS = np.inf
        minTerm = ''
        hyperviscRMS = 0
        for term in data_arrays[indx]:
            L2terms = scipy.integrate.trapz(
                    data_arrays[indx][term]**2, dx=dx,
                    axis=0)/(xLen)
            RMSterms = np.sqrt(L2terms)
            print('    '+term+': '+str(RMSterms))
            if term != 'Hyperviscosity' and RMSterms < minRMS:
                minRMS = RMSterms
                minTerm = term
            if term == 'Hyperviscosity':
                hyperviscRMS = RMSterms
        print('    '+'Ratio of '+minTerm+' to hyperviscosity: '+\
                str(minRMS/hyperviscRMS))

        print('Range for P='+str(P_val)+' of term:')
        for term in data_arrays[indx]:
            rangeTerms = data_arrays[indx][term].max() - \
                    data_arrays[indx][term].min()
            print('    '+term+': '+str(rangeTerms.values))

        indx = tuple(map(sum, zip(indx,(1,0))))
        data_array = data_array.copy()
        data_array['Current'] = None
        data_array['Advection'] = None
        data_array['Dispersion'] = None
        data_arrays[indx] = data_array

    ax_title=np.array([[r'$P /(\rho_w g L_0 \epsilon_0) = {P}$',r'$P /(\rho_w g L_0 \epsilon_0) = {P}$'],
        [r'$P /(\rho_w g L_0 \epsilon_0) = {P}$',r'$P /(\rho_w g L_0 \epsilon_0) = {P}$']])

    fig = plot_snapshots_terms_template(data_arrays, norm_by_wavelength=False,
            ax_title=ax_title)

    texplot.savefig(fig,save_prefix+'Terms-Positive-Negative')

def print_solitary_unforced_difference(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Flat-Bottom-Comoving-Validation'

    P = 0
    slope = 0

    filename = data_csv.find_filenames(load_prefix, filename_base,
        parameters={'wave_type' : 'solitary', **kwargs,
            'P' : P, 'slope' : slope})

    # Extract data
    data_array = data_csv.load_data(filename, stack_coords=True)

    # Determine what the longest simulation run time was
    longest_sim_time = 0

    # Remove 'P' parameter
    kwargs.pop('P', None)

    # Remove 'slope' parameter
    kwargs.pop('slope', None)

    snapshots_filename_base = 'Snapshots'
    filenames = data_csv.find_filenames(load_prefix, snapshots_filename_base,
            parameters={'wave_type' : 'solitary', **kwargs},
            allow_multiple_files=True)

    for filename in filenames:
        # Extract data
        temp_data_array = data_csv.load_data(filename, stack_coords=True)

        if not temp_data_array.attrs.get('prebreaking',False):
            # Don't add to the array if it hasn't broken
            continue

        if temp_data_array.attrs['tLen'] > longest_sim_time:
            longest_sim_time = temp_data_array.attrs['tLen']

    # Subtract values at longest_sim_time (or next valid time) from
    # value at first time
    nearest_time_after_longest_sim_time = data_array.sel(
            {'t*sqrt(g/h)':longest_sim_time},
            method='bfill')['t*sqrt(g/h)'].item()
    difference = data_array.sel({'t*sqrt(g/h)':
        nearest_time_after_longest_sim_time}) - data_array[{'t*sqrt(g/h)':0}]

    xLen,_,dx = get_var_stats(data_array,
            periodic=data_array.attrs.get('periodic', True))

    # Take the L2 norm
    L2diff = scipy.integrate.trapz(difference**2, dx=dx,
            axis=0)/(xLen)

    # Normalize by the original L2 norm
    L2orig = scipy.integrate.trapz(
            data_array[{'t*sqrt(g/h)':0}]**2, dx=dx,
            axis=0)/(xLen)
    L2ratio = np.sqrt(L2diff/L2orig)

    print('Normalized, RMS between t*sqrt(g/h)='+str(round(nearest_time_after_longest_sim_time,1))+' and start for '\
            +'unforced solitary wave:'+str(L2ratio))

    maximum = data_array.max(dim='x/h')
    minimum = data_array.min(dim='x/h')
    height = maximum - minimum

    heightRatio = height.sel({'t*sqrt(g/h)':nearest_time_after_longest_sim_time})/\
            height[{'t*sqrt(g/h)':0}]
    print('One minus ratio of height (max-min) between t*sqrt(g/h)='+str(round(nearest_time_after_longest_sim_time,1))+' and start:'+\
            str(1-heightRatio.values))

def print_convergence_profile_difference(load_prefix, save_prefix, *args, **kwargs):

    # Remove 'P' parameter
    kwargs.pop('P', None)

    # Remove 'slope' parameter
    kwargs.pop('slope', None)

    # Must be ordered from finest to coarsest
    filename_bases = [
                'Snapshots',
                'Convergence-Validation-Medium',
                'Convergence-Validation-Coarse',
                ]
    grid_names = ['nominal','medium','coarse']

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((len(filename_bases),1),dtype=object)

    for refinement_indx, grid_refinement_name in enumerate(filename_bases):

        filenames = data_csv.find_filenames(load_prefix, grid_refinement_name,
                parameters={'wave_type' : 'solitary', **kwargs},
                allow_multiple_files=True)

        data_array_list = []
        P_val_list = []
        slope_val_list = []
        for filename in filenames:
            # Extract data
            data_array = data_csv.load_data(filename, stack_coords=True)

            if not data_array.attrs.get('prebreaking',False):
                # Don't add to the array if it hasn't broken
                continue

            # TEMP
            if np.isclose(data_array.attrs['slope'], 0.02):
                continue

            if data_array.size == 0:
                import warnings
                warnings.warn('data_array is empty: '+filename)
                continue

            P_val_list.append(data_array.attrs['P'])
            slope_val_list.append(data_array.attrs['slope'])

            # We already trimmed the results to pre-breaking, so take the
            # final time
            data_array = data_array[{'t*sqrt(g/h)':-1}]
            data_array = data_array.drop('t*sqrt(g/h)')

            data_array_list.append(data_array)

        slope_val_unique_list = np.unique(slope_val_list)
        data_arrays_grouped_by_slope_list = []
        # Concat along P
        for slope_val in slope_val_unique_list:
            indices = np.where(slope_val_list == slope_val)[0]
            data_arrays_matching_slope_list = [data_array_list[index] for
                    index in indices]
            P_val_matching_slope_list = [P_val_list[index] for index in
                    indices]

            data_arrays_matching_slope = xr.concat(data_arrays_matching_slope_list,
                    dim=xr.DataArray(P_val_matching_slope_list,
                    name='P', dims='P'))
            data_arrays_grouped_by_slope_list.append(data_arrays_matching_slope)

        # Concat along slope
        data_arrays[refinement_indx,0] = xr.concat(data_arrays_grouped_by_slope_list,
                dim=xr.DataArray(slope_val_unique_list, name='slope',
                    dims='slope'))

        # Transpose to put P coordinate at end; this makes plotting easier
        data_arrays[refinement_indx,0] = data_arrays[refinement_indx,0].transpose()
        # Remove P parameter attribute
        data_arrays[refinement_indx,0].attrs.pop('P', None)
        data_arrays[refinement_indx,0].attrs.pop('slope', None)

    # Calculate refinement ratios
    refinement_ratios = np.empty([data_arrays.shape[0]-1,data_arrays.shape[1]])
    for iy in range(data_arrays.shape[0]-1):
        # dx = refinement_ratio*f(slope), so we can use any slope to
        # calculate the refinement ratio as long as we are consistent
        _,_,dx_coarse = get_var_stats(
                data_arrays[iy+1,0][{'slope':0}].dropna('x/h'), var='x/h',
                periodic=data_arrays[iy,0].attrs.get('periodic', True))
        _,_,dx_fine = get_var_stats(
                data_arrays[iy,0][{'slope':0}].dropna('x/h'), var='x/h',
                periodic=data_arrays[iy+1,0].attrs.get('periodic', True))

        refinement_ratios[iy,0] = dx_coarse/dx_fine

    # Ensure all the refinement ratios are the same
    refinement_ratio = refinement_ratios[0,0]
    if not np.all(refinement_ratios == refinement_ratio):
        raise ValueError('Different refinement ratios: '+str(refinement_ratios))

    # Subsample so that consecutive pairs of refinement arrays share a
    # grid, and then calculate differences
    differences = np.empty([data_arrays.shape[0]-1,data_arrays.shape[1]],dtype=object)
    for iy in range(data_arrays.shape[0]-1):
        coarsen_step = round(refinement_ratios[iy,0])

        # Group by slope (equivalently, dx) and coarsen
        subsampled_finer = data_arrays[iy,0].groupby('slope').map(lambda x :
                x.dropna('x/h','any')[{'x/h':slice(None,None,coarsen_step)}] \
                        )
        coarser = data_arrays[iy+1,0]

        if not np.array_equal(subsampled_finer['x/h'], coarser['x/h']):
            import warnings
            warnings.warn('Subsampled convergence x-grid not aligned')

        differences[iy,0] = coarser - subsampled_finer

    # Calculate "exact" Romberg interpolated solution
    sol_exact = data_arrays[0,0] + (differences[1,0]*(refinement_ratios[0,0]-1) \
            -differences[0,0]* \
                (refinement_ratios[0,0]*refinement_ratios[1,0]**2- \
                refinement_ratios[0,0]-refinement_ratios[1,0]-1))/( \
            (refinement_ratios[0,0]-1)*(refinement_ratios[1,0]-1) \
                *(refinement_ratios[0,0]*refinement_ratios[1,0]-1))

    errors = np.empty([data_arrays.shape[0],data_arrays.shape[1]],dtype=object)
    for iy in range(data_arrays.shape[0]):

        subsampled_finer = sol_exact
        coarser = data_arrays[iy,0]

        if not np.array_equal(subsampled_finer['x/h'], coarser['x/h']):
            import warnings
            warnings.warn('Subsampled convergence x-grid not aligned')

        errors[iy,0] = coarser - subsampled_finer

    # Calculate the L2 norm
    L2ratios = np.empty([data_arrays.shape[0],data_arrays.shape[1]],dtype=object)
    for iy in range(data_arrays.shape[0]):
        L2ratios_list = []
        for slope in errors[iy,0]['slope']:
            errors_by_slope = errors[iy,0].sel({'slope':slope}).dropna('x/h')

            xLen,_,dx = get_var_stats(errors_by_slope, var='x/h',
                    periodic=data_arrays[iy,0].attrs.get('periodic', True))

            # Take the L2 norm
            L2diff = scipy.integrate.trapz(errors_by_slope**2, dx=dx, axis=0)/(xLen)

            # Normalize by the true solution
            exact = sol_exact.sel({'slope':slope}).dropna('x/h')
            xLen_exact,_,dx_exact = get_var_stats(exact, var='x/h',
                    periodic=data_arrays[iy,0].attrs.get('periodic', True))
            L2exact = scipy.integrate.trapz(exact**2, dx=dx_exact,
                    axis=0)/(xLen_exact)

            L2ratio = xr.DataArray(np.sqrt(L2diff/L2exact),
                    dims=('P'), coords={'P':errors_by_slope['P']})

            L2ratios_list.append(L2ratio)

        L2ratios[iy,0] = xr.concat(L2ratios_list, dim=errors[iy,0]['slope'])

    # Calculate order of convergence
    convergence_orders = np.empty([data_arrays.shape[0]-2,data_arrays.shape[1]],dtype=object)
    for iy in range(data_arrays.shape[0]-2):
        convergence_orders[iy,0] = np.log((L2ratios[iy+2,0]-L2ratios[iy+1,0])/ \
                (L2ratios[iy+1,0]-L2ratios[iy,0]))/np.log(refinement_ratio)

    # Find minimum convergence order
    convergence_order = convergence_orders[0,0]

    # Grid Convergence Index safety factor
    safety_factor = 1.25

    # Calculate Grid Convergence Index
    grid_convergence_indices = np.empty([data_arrays.shape[0]-1,data_arrays.shape[1]],dtype=object)
    for iy in range(data_arrays.shape[0]-1):
        relative_error = L2ratios[iy,0]
        grid_convergence_indices[iy,0] = safety_factor*np.abs(relative_error)/(refinement_ratio**convergence_order-1)

    print('Using a safety factor='+str(safety_factor)+ \
            ' and refinement ratio='+str(refinement_ratio)+ \
            ' we find a convergence order='+str(convergence_order.values))
    for iy in range(len(grid_names)-1):
        print('Between the '+grid_names[iy]+' and '+grid_names[iy+1]+' grids,' \
                +' the profile has' \
                +' Grid Convergence Indices ' \
                +str(grid_convergence_indices[iy,0]) \
                +' with mean=' \
                +str(grid_convergence_indices[iy,0].mean()) \
                +', min='+str(grid_convergence_indices[iy,0].min()) \
                +', and max='+str(grid_convergence_indices[iy,0].max()))
        print('Between the '+grid_names[iy]+' and '+grid_names[iy+1]+' grids,' \
                +' the L2 fractional error is ' \
                +str(L2ratios[iy,0]) \
                +' with mean='+str(L2ratios[iy,0].mean()) \
                +', min='+str(L2ratios[iy,0].min()) \
                +', and max='+str(L2ratios[iy,0].max()))

def print_convergence_breakpoint_difference(load_prefix, save_prefix, *args, **kwargs):

    # Remove 'P' parameter
    kwargs.pop('P', None)

    # Remove 'slope' parameter
    kwargs.pop('slope', None)

    # Must be ordered from finest to coarsest
    filename_bases = [
                'Water-Velocities',
                'Convergence-Water-Velocities-Medium',
                'Convergence-Water-Velocities-Coarse',
                ]
    grid_names = ['nominal','medium','coarse']

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((len(filename_bases),1),dtype=object)

    for refinement_indx, grid_refinement_name in enumerate(filename_bases):

        filenames = data_csv.find_filenames(load_prefix, grid_refinement_name,
                parameters={'wave_type' : 'solitary', **kwargs},
                allow_multiple_files=True)

        data_array_list = []
        P_val_list = []
        slope_val_list = []
        for filename in filenames:
            # Extract data
            data_array = data_csv.load_data(filename, stack_coords=True)

            if not data_array.attrs.get('prebreaking',False):
                # Don't add to the array if it hasn't broken
                continue

            # TEMP slope=0.01 and P = 0.05 is missing
            if np.isclose(data_array.attrs['P'],0.05):
                continue

            if data_array.size == 0:
                import warnings
                warnings.warn('data_array is empty: '+filename)
                continue

            P_val_list.append(data_array.attrs['P'])
            slope_val_list.append(data_array.attrs['slope'])

            # We already trimmed the results to pre-breaking, so take the
            # final time
            data_array = data_array[{'t*sqrt(g/h)':-1}]
            data_array = data_array.drop('t*sqrt(g/h)')

            data_array_list.append(data_array)

        slope_val_unique_list = np.unique(slope_val_list)
        data_arrays_grouped_by_slope_list = []
        # Concat along P
        for slope_val in slope_val_unique_list:
            indices = np.where(slope_val_list == slope_val)[0]
            data_arrays_matching_slope_list = [data_array_list[index] for
                    index in indices]
            P_val_matching_slope_list = [P_val_list[index] for index in
                    indices]

            data_arrays_matching_slope = xr.concat(data_arrays_matching_slope_list,
                    dim=xr.DataArray(P_val_matching_slope_list,
                    name='P', dims='P'))
            data_arrays_grouped_by_slope_list.append(data_arrays_matching_slope)

        # Concat along slope
        data_arrays[refinement_indx,0] = xr.concat(data_arrays_grouped_by_slope_list,
                dim=xr.DataArray(slope_val_unique_list, name='slope',
                    dims='slope'))

        # Transpose to put P coordinate at end; this makes plotting easier
        data_arrays[refinement_indx,0] = data_arrays[refinement_indx,0].transpose()
        # Remove P parameter attribute
        data_arrays[refinement_indx,0].attrs.pop('P', None)
        data_arrays[refinement_indx,0].attrs.pop('slope', None)

    # Calculate refinement ratios
    refinement_ratios = np.empty([data_arrays.shape[0]-1,data_arrays.shape[1]])
    for iy in range(data_arrays.shape[0]-1):
        # dx = refinement_ratio*f(slope), so we can use any slope to
        # calculate the refinement ratio as long as we are consistent
        _,_,dx_coarse = get_var_stats(
                data_arrays[iy+1,0][{'slope':0}].dropna('x/h'), var='x/h',
                periodic=data_arrays[iy,0].attrs.get('periodic', True))
        _,_,dx_fine = get_var_stats(
                data_arrays[iy,0][{'slope':0}].dropna('x/h'), var='x/h',
                periodic=data_arrays[iy+1,0].attrs.get('periodic', True))

        refinement_ratios[iy,0] = dx_coarse/dx_fine

    # Ensure all the refinement ratios are the same
    refinement_ratio = refinement_ratios[0,0]
    if not np.all(refinement_ratios == refinement_ratio):
        raise ValueError('Different refinement ratios: '+str(refinement_ratios))
        refinement_ratio = np.mean(refinement_ratios[:,0])

    # Calculate breakpoints
    for refinement_indx, grid_refinement_name in enumerate(filename_bases):

        def breaking_locations(profile):
            profile = profile.dropna('x/h','any').squeeze()

            # Determine where on the wave the pre-breaking condition is met;
            # note that these final snapshots were chosen so that max(Froude) on
            # the wave was the pre-breaking criterion, so we only need to find
            # the location of the Froude maximum. And since Froude(x) is
            # proportional to u(x), we can just find the maximum of the water
            # velocity
            break_locations = interpolated_peak_coords(profile,
                    num_peaks=1, dim_to_search='x/h',
                    periodic=profile.attrs.get('periodic', True))
            # If a given condition never reaches breaking_slope, it will return
            # the first index; so replace these occurrences with np.nan
            break_locations = break_locations.where(break_locations !=
                    profile['x/h'][0], np.nan)

            # Calculate the shoreline by assuming the local slope is constant
            shoreline = xr.apply_ufunc(depth,
                    break_locations*np.sqrt(profile.attrs['mu']),
                    break_locations['slope'],
                    kwargs={'mu' : profile.attrs['mu'],
                        'mirror_domain_boundary' : profile.attrs.get('mirror_domain_boundary', None),
                        **({'shelf_break' :
                            profile.attrs.get('shelf_break',
                                None)} if
                            profile.attrs.get('shelf_break',
                                None) is not None else {}),
                        **({'slope_break_param' :
                            profile.attrs.get('slope_break_param',
                                None)} if
                            profile.attrs.get('slope_break_param',
                                None) is not None else {}),
                        **({'min_depth' :
                            profile.attrs.get('min_depth', None)}
                            if profile.attrs.get('min_depth',
                                None) is not None else {})
                        },
                    vectorize=True)\
            / xr.apply_ufunc(depth_deriv,
                    break_locations*np.sqrt(profile.attrs['mu']),
                    break_locations['slope'],
                    kwargs={'mu' : profile.attrs['mu'],
                        'mirror_domain_boundary' : profile.attrs.get('mirror_domain_boundary', None),
                        **({'shelf_break' :
                            profile.attrs.get('shelf_break',
                                None)} if
                            profile.attrs.get('shelf_break',
                                None) is not None else {}),
                        **({'slope_break_param' :
                            profile.attrs.get('slope_break_param',
                                None)} if
                            profile.attrs.get('slope_break_param',
                                None) is not None else {}),
                        **({'min_depth' :
                            profile.attrs.get('min_depth', None)}
                            if profile.attrs.get('min_depth',
                                None) is not None else {})
                        },
                    vectorize=True)\
            / np.sqrt(profile.attrs['mu'])

            # Calculate surfzone width
            surfzone_width = break_locations-shoreline.sel({'P':0})
            fractional_surfzone_width_change = (surfzone_width -
                    surfzone_width.sel({'P':0}))/surfzone_width.sel({'P':0})

            fractional_surfzone_width_change.attrs = profile.attrs

            return fractional_surfzone_width_change

        # Calculate breaking location for each slope separately
        data_arrays[refinement_indx,0] = data_arrays[refinement_indx,0]\
                .groupby('slope').map(breaking_locations)

        # Remove P=0 since its fractional pre-breaking width change is
        # zero by definition
        data_arrays[refinement_indx,0] = data_arrays[refinement_indx,0].drop_sel({'P':[0]})

    # Calculate differences in fraction pre-breaking width change
    differences = np.empty([data_arrays.shape[0]-1,data_arrays.shape[1]],dtype=object)
    for iy in range(data_arrays.shape[0]-1):
        differences[iy,0] = data_arrays[iy+1,0]-data_arrays[iy,0]

    # Calculate order of convergence
    convergence_orders = np.empty([data_arrays.shape[0]-2,data_arrays.shape[1]],dtype=object)
    for iy in range(data_arrays.shape[0]-2):
        convergence_orders[iy,0] = np.log(differences[iy+1,0]/differences[iy,0])/np.log(refinement_ratio)

    # Find minimum convergence order
    convergence_order = np.min(convergence_orders[:,0])

    # Grid Convergence Index safety factor
    safety_factor = 1.25

    # Calculate Grid Convergence Index
    grid_convergence_indices = np.empty([data_arrays.shape[0]-1,data_arrays.shape[1]],dtype=object)
    for iy in range(data_arrays.shape[0]-1):
        relative_error = (data_arrays[iy+1,0]-data_arrays[iy,0])/data_arrays[iy,0]
        grid_convergence_indices[iy,0] = safety_factor*np.abs(relative_error)/(refinement_ratio**convergence_order-1)

    print('Using a safety factor='+str(safety_factor)+ \
            ' and refinement ratio='+str(refinement_ratio)+ \
            ' we find a convergence order='+str(convergence_order.values))
    for iy in range(len(grid_names)-1):
        print('Between the '+grid_names[iy]+' and '+grid_names[iy+1]+' grids,' \
                +' the fractional pre-breaking zone width change has ' \
                +' Grid Convergence Indices is '\
                +str(grid_convergence_indices[iy,0]) \
                +' with max=' \
                +str(grid_convergence_indices[iy,0].mean().values) \
                +', min='+str(grid_convergence_indices[iy,0].min().values) \
                +', and max='+str(grid_convergence_indices[iy,0].max().values))

def fit_sech(profile):

    x = profile['x/h']
    t = profile['t*sqrt(g/h)']
    eps = profile.attrs['eps']

    # Fit with sech^2
    H = np.empty(t.size)
    x_center = np.empty(t.size)
    for elem,_ in enumerate(t):
        x_peak = interpolated_peak_coords(profile[{'t*sqrt(g/h)':elem}],
            num_peaks=1, dim_to_search='x/h',
            periodic=profile[{'t*sqrt(g/h)':elem}].attrs.get('periodic', True))
        h_on_h_0 = depth(
                x_peak*np.sqrt(profile.attrs['mu']),
                profile.attrs['slope'],
                **{'mu' : profile.attrs['mu'],
                    'mirror_domain_boundary' : profile.attrs.get('mirror_domain_boundary', None),
                    **({'shelf_break' :
                        profile.attrs.get('shelf_break',
                            None)} if
                        profile.attrs.get('shelf_break',
                            None) is not None else {}),
                    **({'slope_break_param' :
                        profile.attrs.get('slope_break_param',
                            None)} if
                        profile.attrs.get('slope_break_param',
                            None) is not None else {}),
                    **({'min_depth' :
                        profile.attrs.get('min_depth', None)}
                        if profile.attrs.get('min_depth',
                            None) is not None else {})
                    })

        def assumed_sech(x,H,x_center,h_on_h_0=1):
            return eps*h_on_h_0*H/np.cosh(np.sqrt(3/4*eps*H)*(x-x_center)/h_on_h_0)**2

        def cost(params, x, result, h_on_h_0=1):
            H,x_center = params
            model = assumed_sech(x,H,x_center,h_on_h_0=h_on_h_0)
            cost = np.sum(np.abs(result - model))
            return cost

        def jacobian(params, x, result, h_on_h_0=1):
            H,x_center = params
            model = assumed_sech(x,H,x_center,h_on_h_0=h_on_h_0)
            jac = np.array([
                np.sum((
                    eps*h_on_h_0/np.cosh(np.sqrt(3/4*eps*H)*(x-x_center)/h_on_h_0)**2\
                            -np.sqrt(3/4*eps/H)*eps*H/np.cosh(np.sqrt(3/4*eps*H)*(x-x_center)/h_on_h_0)**2\
                            *np.tanh(np.sqrt(3/4*eps*H)*(x-x_center)/h_on_h_0)
                )*np.sign(result-model)),
                np.sum((
                    2*np.sqrt(3/4*eps*H)*eps*H\
                            /np.cosh(np.sqrt(3/4*eps*H)*(x-x_center)/h_on_h_0)**2\
                            *np.tanh(np.sqrt(3/4*eps*H)*(x-x_center)/h_on_h_0)
                )*np.sign(result-model))
                ])
            return jac

        max_loc = interpolated_peak_coords(profile[{'t*sqrt(g/h)':elem}],
            num_peaks=1, dim_to_search='x/h',
            periodic=profile[{'t*sqrt(g/h)':elem}].attrs.get('periodic', True))
        max_height = profile[{'t*sqrt(g/h)':elem}].max()

        # Require that H be positive
        bounds = ((0,None),(None,None))

        result = minimize(cost, x0=(max_height/eps/h_on_h_0, max_loc),
                args=(x.values,
                    profile[{'t*sqrt(g/h)':elem}].values, h_on_h_0),
                bounds=bounds, jac=jacobian)

        H[elem] = result.x[0] # store height
        x_center[elem] = result.x[1] # store center location

    # Convert H and x_center to DataArrays
    H = xr.DataArray(H,
            dims=['t*sqrt(g/h)'],
            coords={'t*sqrt(g/h)': profile['t*sqrt(g/h)']})
    x_center = xr.DataArray(x_center,
            dims=['t*sqrt(g/h)'],
            coords={'t*sqrt(g/h)': profile['t*sqrt(g/h)']})

    return H, x_center

def symmetric_approximation(profile):
    ## Calculate approximate symmetric, sech^2 profile

    # Calculate maximum
    eps = profile.attrs['eps']

    # Generate sech-centered coordinate
    profile = sech_centered_coord(profile)

    # Get profile height
    H,_ = fit_sech(profile)

    x_peak = interpolated_peak_coords(profile,
        num_peaks=1, dim_to_search='x/h',
        periodic=profile.attrs.get('periodic', True))
    h_on_h_0 = xr.apply_ufunc(depth,
        x_peak*np.sqrt(profile.attrs['mu']),
        kwargs={'slope' : profile.attrs['slope'],
        'mu' : profile.attrs['mu'],
        'mirror_domain_boundary' :
            profile.attrs.get('mirror_domain_boundary', None),
        **({'shelf_break' :
            profile.attrs.get('shelf_break',
                None)} if
            profile.attrs.get('shelf_break',
                None) is not None else {}),
        **({'slope_break_param' :
            profile.attrs.get('slope_break_param',
                None)} if
            profile.attrs.get('slope_break_param',
                None) is not None else {}),
        **({'min_depth' :
            profile.attrs.get('min_depth', None)}
            if profile.attrs.get('min_depth',
                None) is not None else {})
        })

    # Create symmetric, sech^2 profile
    symmetric_approx = eps*h_on_h_0*H/np.cosh(np.sqrt(3/4*eps*H)*\
            (profile.coords['(x-x_center)/h'])/h_on_h_0)**2

    return symmetric_approx

def sech_centered_coord(profile):
    # Get center of sech^2
    _,x_center = fit_sech(profile)

    # Boost into sech-centered frame
    profile = profile.assign_coords({'(x-x_center)/h':
        profile.coords['x/h']-x_center})

    return profile

def plot_pos_neg_solitary_tail(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Snapshots'

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((2,1),dtype=object)

    P = float(kwargs.get('P'))

    for indx_num, P_val in enumerate([P,-P]):
        parameters = parameters={'wave_type' : 'solitary', **kwargs,
                'P' : P_val}
        filename = data_csv.find_filenames(load_prefix, filename_base,
                parameters=parameters)

        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        # Create symmetric approximation
        symmetric_approx = symmetric_approximation(data_array)
        data_array.attrs['wave_type'] = 'tail'

        indx = np.unravel_index(indx_num,data_arrays.shape)
        data_arrays[indx] = data_array - symmetric_approx
        data_arrays[indx].attrs = data_array.attrs

    ax_title=np.array([[r'$P /(\rho_w g L_0 \epsilon_0) = {P}$'],
        [r'$P /(\rho_w g L_0 \epsilon_0) = {P}$']])
    ax_xlabel=r'Reference wave-centered distance $\tilde{{x}}/h_0$'
    ax_ylabel='Profile'+'\n'+r'change $\Delta \eta/h_0$'

    fig = plot_snapshots_template(data_arrays, norm_by_wavelength=False,
            ax_title=ax_title,
            ax_xlabel=ax_xlabel,
            ax_ylabel=ax_ylabel,
            x_coordinate='(x-x_center)/h',
            line_coord='t*sqrt(g/h)',
            sharey=True,
            plot_bathymetry=False)

    # Zoom in on wave
    for ax in fig.axes:
        leftLim = ax.get_xlim()[0]
        leftLim = max(leftLim,-55)
        ax.set_xlim(left=leftLim,right=15)

    texplot.savefig(fig,save_prefix+'Snapshots-Positive-Negative-Tail')

def plot_pos_neg_solitary_tail_thumbnail(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Snapshots'

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((1,1),dtype=object)

    P = float(kwargs.get('P'))

    parameters = parameters={'wave_type' : 'solitary', **kwargs,
            'P' : P}
    filename = data_csv.find_filenames(load_prefix, filename_base,
            parameters=parameters)

    # Extract data
    data_array = data_csv.load_data(filename, stack_coords=True)

    # Create symmetric approximation
    symmetric_approx = symmetric_approximation(data_array)
    data_array.attrs['wave_type'] = 'tail'

    data_arrays[0,0] = data_array - symmetric_approx
    data_arrays[0,0].attrs = data_array.attrs
    # Only show first and last
    data_arrays[0,0] = data_arrays[0,0].where(
            (data_arrays[0,0].coords['t*sqrt(g/h)'] < 1)
            | (data_arrays[0,0].coords['t*sqrt(g/h)'] > 2)
            ,drop=True)

    fig = plot_snapshots_template(data_arrays, norm_by_wavelength=False,
            ax_title='',
            ax_xlabel='',
            ax_ylabel='',
            x_coordinate='(x-x_center)/h',
            line_coord='t*sqrt(g/h)',
            show_legend=False,
            wind_arrows=False,
            plot_bathymetry=False)

    fig_size_cm = np.array([2.4,2])
    fig_size_in = fig_size_cm/2.54
    fig.set_size_inches(fig_size_in)

    # Zoom in on wave
    for ax in fig.axes:
#        ax.set_xlim(right=10)
        ax.axis('off')
        lines = ax.get_lines()
        for line in lines:
            line.set_linestyle('-')

    fig.set_tight_layout({'pad':0.1})

    texplot.savefig(fig,save_prefix+'Snapshots-Positive-Negative-Tail-Thumbnail')

def plot_pos_neg_solitary_and_sech(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Snapshots'

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((2,1),dtype=object)

    P = float(kwargs.get('P'))

    for indx_num, P_val in enumerate([P,-P]):
        parameters={'wave_type' : 'solitary', **kwargs, 'P' : P_val}
        filename = data_csv.find_filenames(load_prefix, filename_base,
            parameters=parameters)

        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        # Create symmetric approximation
        symmetric_approx = symmetric_approximation(data_array)
        data_array.attrs['wave_type'] = 'tail'

        # Generate sech-centered coordinate
        data_array = sech_centered_coord(data_array)

        indx = np.unravel_index(indx_num,data_arrays.shape)
        data_arrays[indx] = xr.concat([
            data_array, symmetric_approx], dim='t*sqrt(g/h)')
        data_arrays[indx].attrs = data_array.attrs

    ax_title=np.array([[r'$P /(\rho_w g L_0 \epsilon_0) = {P}$'],
        [r'$P /(\rho_w g L_0 \epsilon_0) = {P}$']])
    ax_xlabel=r'Reference wave-centered distance $\tilde{{x}}/h_0$'

    fig = plot_snapshots_template(data_arrays, norm_by_wavelength=False,
            line_coord='t*sqrt(g/h)',
            x_coordinate='(x-x_center)/h',
            ax_xlabel=ax_xlabel,
            ax_title=ax_title,
            plot_bathymetry=False)

    # Zoom in on crest
    for ax in fig.axes:
        ax.set_xlim([-20,10])

    texplot.savefig(fig,save_prefix+'Snapshots-Positive-Negative-and-Sech')

def initial_shelf(profile, heights):
    # Source: Knickerbocker and Newell, J Stat Phys, 1985
    depths = xr.apply_ufunc(depth,
        profile['x/h']*np.sqrt(profile.attrs['mu']),
        profile.attrs['slope'],
        kwargs={'mu' : profile.attrs['mu'],
            'mirror_domain_boundary' : profile.attrs.get('mirror_domain_boundary', None),
            **({'shelf_break' :
                profile.attrs.get('shelf_break',
                    None)} if
                profile.attrs.get('shelf_break',
                    None) is not None else {}),
            **({'slope_break_param' :
                profile.attrs.get('slope_break_param',
                    None)} if
                profile.attrs.get('slope_break_param',
                    None) is not None else {}),
            **({'min_depth' :
                profile.attrs.get('min_depth', None)}
                if profile.attrs.get('min_depth',
                    None) is not None else {})
            },
        vectorize=True)
    depths_deriv = xr.apply_ufunc(depth_deriv,
        profile['x/h']*np.sqrt(profile.attrs['mu']),
        profile.attrs['slope'],
        kwargs={'mu' : profile.attrs['mu'],
            'mirror_domain_boundary' : profile.attrs.get('mirror_domain_boundary', None),
            **({'shelf_break' :
                profile.attrs.get('shelf_break',
                    None)} if
                profile.attrs.get('shelf_break',
                    None) is not None else {}),
            **({'slope_break_param' :
                profile.attrs.get('slope_break_param',
                    None)} if
                profile.attrs.get('slope_break_param',
                    None) is not None else {}),
            **({'min_depth' :
                profile.attrs.get('min_depth', None)}
                if profile.attrs.get('min_depth',
                    None) is not None else {})
            },
        vectorize=True)

    init_shelf = -3/np.sqrt(heights)*depths_deriv*depths**2*profile.attrs['eps']

    return init_shelf

def calculate_shelf(profile, peak_times, heights):
    # Calculate height of shelf when it is initially shed off the main
    # solitary wave due to momentum conservation
    initial_shelf_height = initial_shelf(profile, heights)

    from useful_functions import x_greens_law, x_greens_law_approx

    # Approximate depth as linear?
    approx_linear_depth = True
    greens_law = x_greens_law_approx if approx_linear_depth else x_greens_law
    # Using the x location of the peak at each time point as the x0 and
    # t0, calculate where the peak (x0) would propagate to by the final
    # time t
    final_location = xr.apply_ufunc(greens_law,
                profile['t*sqrt(g/h)']*np.sqrt(profile.attrs['mu']),
                peak_times*np.sqrt(profile.attrs['mu']),
                peak_times['x/h']*np.sqrt(profile.attrs['mu']),
                profile.attrs['slope'],
                kwargs={'mu' : profile.attrs['mu'],
                    'mirror_domain_boundary' : profile.attrs.get('mirror_domain_boundary', None),
                    **({'shelf_break' :
                        profile.attrs.get('shelf_break',
                            None)} if
                        profile.attrs.get('shelf_break',
                            None) is not None else {}),
                    **({'slope_break_param' :
                        profile.attrs.get('slope_break_param',
                            None)} if
                        profile.attrs.get('slope_break_param',
                            None) is not None else {}),
                    **({'min_depth' :
                        profile.attrs.get('min_depth', None)}
                        if profile.attrs.get('min_depth',
                            None) is not None else {})
                    },
                input_core_dims=[[],[],[],[]],
                vectorize=True)/np.sqrt(profile.attrs['mu'])

    final_shelf_height = initial_shelf_height*(
            xr.apply_ufunc(depth,
                final_location*np.sqrt(profile.attrs['mu']),
                profile.attrs['slope'],
                kwargs={'mu' : profile.attrs['mu'],
                    'mirror_domain_boundary' : profile.attrs.get('mirror_domain_boundary', None),
                    **({'shelf_break' :
                        profile.attrs.get('shelf_break',
                            None)} if
                        profile.attrs.get('shelf_break',
                            None) is not None else {}),
                    **({'slope_break_param' :
                        profile.attrs.get('slope_break_param',
                            None)} if
                        profile.attrs.get('slope_break_param',
                            None) is not None else {}),
                    **({'min_depth' :
                        profile.attrs.get('min_depth', None)}
                        if profile.attrs.get('min_depth',
                            None) is not None else {})
                    },
                vectorize=True)
            /xr.apply_ufunc(depth,
                profile['x/h']*np.sqrt(profile.attrs['mu']),
                profile.attrs['slope'],
                kwargs={'mu' : profile.attrs['mu'],
                    'mirror_domain_boundary' : profile.attrs.get('mirror_domain_boundary', None),
                    **({'shelf_break' :
                        profile.attrs.get('shelf_break',
                            None)} if
                        profile.attrs.get('shelf_break',
                            None) is not None else {}),
                    **({'slope_break_param' :
                        profile.attrs.get('slope_break_param',
                            None)} if
                        profile.attrs.get('slope_break_param',
                            None) is not None else {}),
                    **({'min_depth' :
                        profile.attrs.get('min_depth', None)}
                        if profile.attrs.get('min_depth',
                            None) is not None else {})
                    },
                vectorize=True)
            )**(-1/4)

    shelf = None
    shelf_list = []
    for tNum, _ in enumerate(profile['t*sqrt(g/h)']):
        shelf_temp = final_shelf_height[{'t*sqrt(g/h)':tNum}].\
                assign_coords({'x_final/h':final_location[{'t*sqrt(g/h)':tNum}]})
        shelf_temp = shelf_temp.swap_dims({'x/h':'x_final/h'})
        shelf_temp.name = tNum
        shelf_list.append(shelf_temp)
    shelf = xr.concat(shelf_list, dim=profile['t*sqrt(g/h)'])

    # final_location includes contributions from the peak propagating
    # forward (in time and in space, since speed>0) and propagating
    # backwards (in time and in space); the latter is unphysical, so
    # remove any points where final_location<x0
    shelf = shelf.where(shelf['x_final/h']>shelf['x/h'])
    shelf = shelf.drop('x/h')
    shelf = shelf.rename({'x_final/h':'x/h'})

    # Note: an interpolation would be more accurate here
    shelf = shelf.reindex_like(profile, method='nearest')

    return shelf

def plot_pos_neg_solitary_and_shelf(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Snapshots'

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((3,1),dtype=object)

    P = float(kwargs.get('P'))

    for indx_num, P_val in enumerate([0*P,0,-0*P]):
        parameters={'wave_type' : 'solitary', **kwargs, 'P' : P_val}
        filename = data_csv.find_filenames(load_prefix, filename_base,
            parameters=parameters)

        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        # Extract heights and peak times
        try:
            statistics_filename = data_csv.find_filenames(load_prefix,
                    'Shape-Statistics', parameters=data_array.attrs)
        except:
            # There were no statistics filenames
            pass
        else:
            # Extract data
            statistics = data_csv.load_data(statistics_filename, stack_coords=False)

            # There was a statistics filenames
            peak_times = statistics['t_peak*sqrt(g/h)']
            heights = statistics['max(eta)/h']

        # Calculate shelf
        shelf = calculate_shelf(data_array, peak_times, heights)

        # Create symmetric approximation
        symmetric_approx = symmetric_approximation(data_array)
        data_array.attrs['wave_type'] = 'tail'

        # Generate sech-centered coordinate
        data_array = sech_centered_coord(data_array)
        _,x_center = fit_sech(data_array)
        shelf = shelf.assign_coords({'(x-x_center)/h':
            shelf.coords['x/h']-x_center})

        indx = np.unravel_index(indx_num,data_arrays.shape)
        data_arrays[indx] = xr.concat([
            data_array, symmetric_approx+shelf.fillna(0)], dim='t*sqrt(g/h)')
        data_arrays[indx].attrs = data_array.attrs

    ax_title=np.array([[r'$P /(\rho_w g L_0 \epsilon_0) = {P}$'],
        [r'$P /(\rho_w g L_0 \epsilon_0) = {P}$']])
    ax_xlabel=r'Reference wave-centered distance $\tilde{{x}}/h_0$'

    def plotter(data_array, x_name, axis):
        axis.plot(data_array[x_name], data_array, '-')

    fig = plot_snapshots_template(data_arrays, norm_by_wavelength=False,
            line_coord='t*sqrt(g/h)',
            x_coordinate='(x-x_center)/h',
            ax_xlabel=ax_xlabel,
            ax_title=ax_title,
            plot_bathymetry=False,
            plotter=plotter)

    # Zoom in on crest
    for ax in fig.axes:
        ax.set_xlim([-20,10])

    texplot.savefig(fig,save_prefix+'Snapshots-Positive-Negative-and-Shelf')

def plot_pos_cnoidal(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Snapshots'

    filename = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type' : 'cnoidal', **kwargs})

    # Extract data
    data_array = data_csv.load_data(filename, stack_coords=True)

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((1,1),dtype=object)
    data_arrays[0,0] = data_array

    fig = plot_snapshots_template(data_arrays)

    texplot.savefig(fig,save_prefix+'Snapshots-Cnoidal')

def plot_neg_cnoidal(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Snapshots'

    kwargs['P'] = -kwargs['P']
    filename = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type' : 'cnoidal', **kwargs})

    # Extract data
    data_array = data_csv.load_data(filename, stack_coords=True)

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((1,1),dtype=object)
    data_arrays[0,0] = data_array

    fig = plot_snapshots_template(data_arrays,
            show_inflection_points=True)

    texplot.savefig(fig,save_prefix+'Snapshots-Negative-Cnoidal')

def plot_pos_neg_cnoidal(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Snapshots'

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((2,2),dtype=object)

    mu = float(kwargs.get('mu'))
    P = float(kwargs.get('P'))

    for indx_num, (P_val, mu_val) in enumerate(itertools.product([P,-P],
        round_sig_figs([mu,7/8*mu]))):

        filename = data_csv.find_filenames(load_prefix, filename_base,
                parameters={'wave_type' : 'cnoidal', **kwargs,
                    'P' : P_val, 'mu' : mu_val})

        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        indx = np.unravel_index(indx_num,data_arrays.shape)
        data_arrays[indx] = data_array

    fig = plot_snapshots_template(data_arrays, show_inflection_points=True)

    texplot.savefig(fig,save_prefix+'Snapshots-Positive-Negative-Cnoidal')

def plot_pos_neg_cnoidal_GM(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Snapshots'

    kwargs['forcing_type'] = 'GM'

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((2,1),dtype=object)

    P = float(kwargs.get('P'))

    for indx_num, P_val in enumerate([P,-P]):
        filename = data_csv.find_filenames(load_prefix, filename_base,
                parameters={'wave_type' : 'cnoidal', **kwargs,
                    'P' : P_val})

        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        indx = np.unravel_index(indx_num,data_arrays.shape)
        data_arrays[indx] = data_array

    fig = plot_snapshots_template(data_arrays, show_inflection_points=True)

    texplot.savefig(fig,save_prefix+'Snapshots-Positive-Negative-Cnoidal-GM')

def plot_pos_neg_slope_solitary(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Slopes'

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((2,1),dtype=object)

    P = float(kwargs.get('P'))

    for indx_num, P_val in enumerate([P,-P]):
        filename = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type' : 'solitary', **kwargs,
                'P' : P_val})

        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        indx = np.unravel_index(indx_num,data_arrays.shape)
        data_arrays[indx] = np.abs(data_array)
        data_arrays[indx].attrs = data_array.attrs

    fig = plot_snapshots_template(data_arrays, norm_by_wavelength=False,
            ax_ylabel=r'Wave slope $\partial \eta/ \partial x$',
            show_inflection_points=True, inflections_to_check=5)

    texplot.savefig(fig,save_prefix+'Slopes-Positive-Negative')

def plot_pos_neg_slope_cnoidal(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Slopes'

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((2,2),dtype=object)

    mu = float(kwargs.get('mu'))
    P = float(kwargs.get('P'))

    for indx_num, (P_val, mu_val) in enumerate(itertools.product([P,-P],
        round_sig_figs([mu,7/8*mu]))):

        filename = data_csv.find_filenames(load_prefix, filename_base,
                parameters={'wave_type' : 'cnoidal', **kwargs,
                    'P' : P_val, 'mu' : mu_val})

        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        indx = np.unravel_index(indx_num,data_arrays.shape)
        data_arrays[indx] = np.abs(data_array)
        data_arrays[indx].attrs = data_array.attrs

    fig = plot_snapshots_template(data_arrays,
            ax_ylabel=r'Wave slope $\partial \eta/ \partial x$',
            show_inflection_points=True, inflections_to_check=5)

    texplot.savefig(fig,save_prefix+'Slopes-Positive-Negative-Cnoidal')

def plot_pos_neg_slope_cnoidal_GM(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Slopes'

    kwargs['forcing_type'] = 'GM'

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((2,1),dtype=object)

    P = float(kwargs.get('P'))

    for indx_num, P_val in enumerate([P,-P]):
        filename = data_csv.find_filenames(load_prefix, filename_base,
                parameters={'wave_type' : 'cnoidal', **kwargs,
                    'P' : P_val})

        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        indx = np.unravel_index(indx_num,data_arrays.shape)
        data_arrays[indx] = np.abs(data_array)
        data_arrays[indx].attrs = data_array.attrs

    fig = plot_snapshots_template(data_arrays,
            ax_ylabel=r'Wave slope $\partial \eta/ \partial x$',
            show_inflection_points=True, inflections_to_check=5)

    texplot.savefig(fig,save_prefix+'Slopes-Positive-Negative-Cnoidal-GM')

def plot_quality_control(load_prefix, save_prefix, *args, **kwargs):
    for filename_base in ['Snapshots']:

        filenames = data_csv.find_filenames(load_prefix,
                filename_base, allow_multiple_files=True)

        for filename in filenames:

            ax_ylabel_list = []
            data_array_list = []

            # Extract data
            data_array = data_csv.load_data(filename, stack_coords=True)

            # Append additional parameters
            data_array.attrs['L_0/h_0'] = np.sqrt(2/3/data_array.attrs['eps'])
            if data_array.attrs.get('slope',0)  == 0:
                data_array.attrs['L_beach/h_0'] = np.inf
            else:
                data_array.attrs['L_beach/h_0'] = 1/data_array.attrs['slope']

            data_array_list.append(data_array)

            ax_ylabel_list.append('Wave'+'\n'+r'profile $\eta / h_0$')

            # Did we calculate slopes?
            try:
                slope_filename = data_csv.find_filenames(load_prefix,
                        'Slopes', parameters=data_array.attrs)
            except:
                # There were no slope filenames
                pass
            else:
                # There was a slope filenames

                # Extract data
                slope_array = data_csv.load_data(slope_filename, stack_coords=True)

                # Append additional parameters
                slope_array.attrs['L_0/h_0'] = np.sqrt(2/3/slope_array.attrs['eps'])
                if slope_array.attrs.get('slope',0)  == 0:
                    slope_array.attrs['L_beach/h_0'] = np.inf
                else:
                    slope_array.attrs['L_beach/h_0'] = 1/slope_array.attrs['slope']

                # Append y-label
                ax_ylabel_list.append(r'Wave'+'\n'+r'slope $\partial \eta/ \partial x$')

                data_array_list.append(slope_array)

            # Did we calculate water velocities?
            try:
                velocity_filename = data_csv.find_filenames(load_prefix,
                        'Water-Velocities', parameters=data_array.attrs)
            except:
                # There were no velocity filenames
                pass
            else:
                # There was a velocity filenames

                # Extract data
                velocity_array = data_csv.load_data(velocity_filename, stack_coords=True)

                # Append additional parameters
                velocity_array.attrs['L_0/h_0'] = np.sqrt(2/3/velocity_array.attrs['eps'])
                if velocity_array.attrs.get('velocity',0)  == 0:
                    velocity_array.attrs['L_beach/h_0'] = np.inf
                else:
                    velocity_array.attrs['L_beach/h_0'] = 1/velocity_array.attrs['velocity']

                # Append y-label
                ax_ylabel_list.append(r'Wave velocity'+'\n'+r'profile $u/\sqrt{{g h_0}}$')

                # Add phase speed
                # Did we calculate maximum?
                try:
                    statistics_filename = data_csv.find_filenames(load_prefix,
                            'Shape-Statistics', parameters=data_array.attrs)
                except:
                    # There were no statistics filenames
                    pass
                else:
                    # Extract data
                    statistics = data_csv.load_data(statistics_filename, stack_coords=False)

                    # There was a statistics filenames
                    heights = statistics['max(eta)/h']

                    depths = xr.apply_ufunc(depth,
                        data_array['x/h']*np.sqrt(data_array.attrs['mu']),
                        data_array.attrs['slope'],
                        kwargs={'mu' : data_array.attrs['mu'],
                            'mirror_domain_boundary' : data_array.attrs.get('mirror_domain_boundary', None),
                            **({'shelf_break' :
                                data_array.attrs.get('shelf_break',
                                    None)} if
                                data_array.attrs.get('shelf_break',
                                    None) is not None else {}),
                            **({'slope_break_param' :
                                data_array.attrs.get('slope_break_param',
                                    None)} if
                                data_array.attrs.get('slope_break_param',
                                    None) is not None else {}),
                            **({'min_depth' :
                                data_array.attrs.get('min_depth', None)}
                                if data_array.attrs.get('min_depth',
                                    None) is not None else {})
                            },
                        vectorize=True)

                    c = np.sqrt(depths+heights)
                    c = c.assign_coords({'t*sqrt(g/h)':np.inf})
                    velocity_array = xr.concat([velocity_array, c],
                            dim='t*sqrt(g/h)')

                data_array_list.append(velocity_array)

            ax_ylabel = atleast_2d(np.array(ax_ylabel_list))

            # Arrange data and parameters into 2d array for plotting
            data_arrays = np.empty((ax_ylabel.size,1),dtype=object)
            for iy,_ in enumerate(data_array_list):
                data_arrays[iy,0] = data_array_list[iy]

            ax_title = r'$\epsilon_0 = {eps}$,'+\
                    r' $P = {P}$,'+\
                    r' $\beta = {slope}$,'+\
                    r' $L_0/h_0 = {L_0/h_0}$,'+\
                    r' $L_b/h_0 = {L_beach/h_0}$,'+\
                    '\n'+\
                    r' $\gamma_0 = {gamma}$'

            fig = plot_snapshots_template(data_arrays, norm_by_wavelength=False,
                    ax_ylabel=ax_ylabel, show_inflection_points=False,
                    plot_bathymetry=True, wind_arrows=False,
                    title_pos=(0,1.2), ax_title=ax_title,
                    all_sharey=False,
                    )

            # Rename files
            base_filename = filename.replace(load_prefix, '').replace('.csv','')

            texplot.savefig(fig,save_prefix+'Quality-Control/'+base_filename)

def plot_slope_statistics_solitary(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Slope-Statistics'

    # Remove 'P' parameter
    kwargs.pop('P', None)

    filenames = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type' : 'solitary', **kwargs},
            allow_multiple_files=True)

    data_array_list = []
    P_val_list = []
    for filename in filenames:
        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=False)

        P_val = float(data_array.attrs['P'])

        P_val_list.append(P_val)
        data_array_list.append(data_array)

    # Arrange data and parameters into 1d array for plotting
    data_arrays = np.empty((1),dtype=object)
    data_arrays[0] = xr.concat(data_array_list, dim=xr.DataArray(P_val_list,
        name='P', dims='P'))
    # Transpose to put P coordinate at end; this makes plotting easier
    data_arrays[0] = data_arrays[0].transpose()
    # Remove P parameter attribute
    data_arrays[0].attrs.pop('P', None)

    fig = plot_shape_statistics_vs_time_template(data_arrays)

    texplot.savefig(fig,save_prefix+'Slope-Skew-Asymm')

def plot_slope_statistics_cnoidal(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Slope-Statistics'

    # Remove 'P' parameter
    kwargs.pop('P', None)

    # Arrange data and parameters into 1d array for plotting
    data_arrays = np.empty((2),dtype=object)

    mu = float(kwargs.get('mu'))

    for indx_num, mu_val in enumerate(round_sig_figs([mu,7/8*mu])):
        filenames = data_csv.find_filenames(load_prefix, filename_base,
                parameters={'wave_type' : 'cnoidal', **kwargs,
                    'mu' : mu_val},
                allow_multiple_files=True)

        data_array_list = []
        P_val_list = []
        for filename in filenames:
            # Extract data
            data_array = data_csv.load_data(filename, stack_coords=False)

            P_val = float(data_array.attrs['P'])

            P_val_list.append(P_val)
            data_array_list.append(data_array)

        data_arrays[indx_num] = xr.concat(data_array_list,
                dim=xr.DataArray(P_val_list, name='P', dims='P'))
        # Transpose to put P coordinate at end; this makes plotting easier
        data_arrays[indx_num] = data_arrays[indx_num].transpose()
        # Remove P parameter attribute
        data_arrays[indx_num].attrs.pop('P', None)

    fig = plot_shape_statistics_vs_time_template(data_arrays)

    texplot.savefig(fig,save_prefix+'Slope-Skew-Asymm-Cnoidal')

def plot_breaking_wave_shape(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Snapshots'

    import copy
    kwargs_orig = copy.deepcopy(kwargs)

    # Remove 'P' parameter
    kwargs.pop('P', None)

    # Remove 'slope' parameter
    kwargs.pop('slope', None)

    filenames = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type' : 'solitary', **kwargs},
            allow_multiple_files=True)

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((3,1),dtype=object)

    data_array_list = []
    P_val_list = []
    slope_val_list = []
    for filename in filenames:
        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        if not data_array.attrs.get('prebreaking',False):
            # Don't add to the array if it hasn't broken
            continue

        P_val_list.append(data_array.attrs['P'])
        slope_val_list.append(data_array.attrs['slope'])

        # We only care about the final time
        data_array = data_array[{'t*sqrt(g/h)':-1}]
        data_array = data_array.drop('t*sqrt(g/h)')

        # Normalize height
        normed_data_array = data_array/data_array.max(dim='x/h')
        normed_data_array.attrs = data_array.attrs
        data_array = normed_data_array

        # Did we calculate water velocities?
        try:
            velocity_filename = data_csv.find_filenames(load_prefix,
                    'Water-Velocities', parameters=data_array.attrs)
        except:
            # There were no velocity filenames
            continue
        else:
            # There was a velocity filenames

            # Extract data
            velocity_array = data_csv.load_data(velocity_filename, stack_coords=True)

            # Determine where on the wave the pre-breaking condition is met;
            # note that these final snapshots were chosen so that max(Froude) on
            # the wave was the pre-breaking criterion, so we only need to find
            # the location of the Froude maximum. And since Froude(x) is
            # proportional to u(x), we can just find the maximum of the water
            # velocity
            break_locations = interpolated_peak_coords(velocity_array,
                    num_peaks=1, dim_to_search='x/h',
                    periodic=velocity_array.attrs.get('periodic', True))
            # If a given condition never reaches breaking_slope, it will return
            # the first index; so replace these occurrences with np.nan
            break_locations = break_locations.where(break_locations !=
                    velocity_array['x/h'][0], np.nan)

            # We only care about the final time
            break_locations = break_locations[{'t*sqrt(g/h)':-1}]

            # Shift so that maximum is at x=0
            data_array = data_array.assign_coords({
                'x_break/h':data_array['x/h']-break_locations})
            data_array = data_array.swap_dims({'x/h':'x_break/h'})
            data_array = data_array.drop('x/h')

            data_array_list.append(data_array)

    slope_val_unique_list = np.unique(slope_val_list)
    data_arrays_grouped_by_slope_list = []
    # Concat along P
    for slope_val in slope_val_unique_list:
        indices = np.where(slope_val_list == slope_val)[0]
        data_arrays_matching_slope_list = [data_array_list[index] for
                index in indices]
        P_val_matching_slope_list = [P_val_list[index] for index in
                indices]

        data_arrays_matching_slope = xr.concat(data_arrays_matching_slope_list,
                dim=xr.DataArray(P_val_matching_slope_list,
                name='P', dims='P'))
        data_arrays_grouped_by_slope_list.append(data_arrays_matching_slope)

    # Concat along slope
    data_arrays[0,0] = xr.concat(data_arrays_grouped_by_slope_list,
            dim=xr.DataArray(slope_val_unique_list, name='slope',
                dims='slope'))

    # Transpose to put P coordinate at end; this makes plotting easier
    data_arrays[0,0] = data_arrays[0,0].transpose()
    # Remove P parameter attribute
    data_arrays[0,0].attrs.pop('P', None)
    data_arrays[0,0].attrs.pop('slope', None)

    # Interpolate
    data_arrays[0,0] = data_arrays[0,0].interpolate_na('x_break/h',
            method='linear')

    x_coordinate = 'x_break/h'

    data_arrays[1,0] = data_arrays[0,0].sel({'P':kwargs_orig['P']})
    data_arrays[1,0].attrs['P'] = data_arrays[1,0]['P'].data
    data_arrays[1,0] = data_arrays[1,0].drop('P')
    data_arrays[1,0] = data_arrays[1,0].sortby('slope')

    data_arrays[2,0] = data_arrays[0,0].sel({'P':-kwargs_orig['P']})
    data_arrays[2,0].attrs['P'] = data_arrays[2,0]['P'].data
    data_arrays[2,0] = data_arrays[2,0].drop('P')
    data_arrays[2,0] = data_arrays[2,0].sortby('slope')

    data_arrays[0,0] = data_arrays[0,0].sel({'slope':kwargs_orig['slope']})
    data_arrays[0,0].attrs['slope'] = data_arrays[0,0]['slope'].data
    data_arrays[0,0] = data_arrays[0,0].drop('slope')
    data_arrays[0,0] = data_arrays[0,0].sortby('P')

    subplot_adjust_params={'left':0.15, 'right':0.79}

    ax_xlabel = r'Distance $(x-x_{{\text{{pb}}}})/h_0$'
    ax_ylabel = 'Normalized'+'\n'+r'profile'+'\n'+r'$\eta / \max_x(\eta)$'

    color_class = ['cyclic', 'sequential', 'sequential']

    ax_title = atleast_2d(np.array([r'Slope $\beta = {slope}$',
        r'Onshore Wind $P>0$', r'Offshore Wind $P<0$']))

    fig = plot_snapshots_template(data_arrays, norm_by_wavelength=False,
            show_inflection_points=False, x_coordinate=x_coordinate,
            wind_arrows=False, ax_xlabel=ax_xlabel, ax_ylabel=ax_ylabel,
            ax_title=ax_title, show_title=True,
            plot_bathymetry=False, sort_lines=False, show_legend=False,
            adjust_ax_lims=False,
            label_padding_horz=0.2,
            color_class=color_class,
            subplot_adjust_params=subplot_adjust_params)

    ax = atleast_2d(fig.axes)
    for iy, ix in np.ndindex(ax.shape):
        # Zoom in on wave
        ax[iy,ix].set_xlim(-15,5)

        # Add horizontal line
        ax[iy,ix].axhline(0.5, color='0.75', zorder=-1)

        # Add legend
        lines = ax[iy,ix].get_lines()
        var = data_arrays[iy,ix].dims[-1]
        title = {'P' : r'Pressure'+'\n'+r'magnitude'+'\n'+ \
                r'$P /(\rho_w g L_0 \epsilon_0)$',
                'slope' : r'Slope $\beta$'}[var]
        bbox_to_anchor = {'P' : (0.9,0.9), 'slope' : (0.9,0.4)}[var]
        legend = fig.legend(lines,
                round_sig_figs(data_arrays[iy,ix].coords[var]),
                title=title, ncol=1, loc='upper center',
                bbox_to_anchor=bbox_to_anchor)

        # Set alignment in case provided legend_title is multilined
        legend.get_title().set_multialignment('center')

    texplot.savefig(fig,save_prefix+'Breaking-Wave-Shape')


def plot_breaking_wave_shape_difference(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Snapshots'

    # Remove 'P' parameter
    kwargs.pop('P', None)

    # Remove 'slope' parameter
    kwargs.pop('slope', None)

    filenames = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type' : 'solitary', **kwargs},
            allow_multiple_files=True)

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((4,1),dtype=object)

    data_array_list = []
    P_val_list = []
    slope_val_list = []
    for filename in filenames:
        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        if not data_array.attrs.get('prebreaking',False):
            # Don't add to the array if it hasn't broken
            continue

        P_val_list.append(data_array.attrs['P'])
        slope_val_list.append(data_array.attrs['slope'])

        # We only care about the final time
        data_array = data_array[{'t*sqrt(g/h)':-1}]
        data_array = data_array.drop('t*sqrt(g/h)')

        # Normalize height
        height = data_array.max(dim='x/h')
        peak_location = interpolated_peak_coords(data_array,
                num_peaks=1, dim_to_search='x/h',
                periodic=data_array.attrs.get('periodic', True))
        h_on_h_0 = depth(peak_location*np.sqrt(data_array.attrs['mu']) ,
                    **{'slope' : data_array.attrs['slope'],
                    'mu' : data_array.attrs['mu'],
                    'mirror_domain_boundary' :
                        data_array.attrs.get('mirror_domain_boundary', None),
                    **({'shelf_break' :
                        data_array.attrs.get('shelf_break',
                            None)} if
                        data_array.attrs.get('shelf_break',
                            None) is not None else {}),
                    **({'slope_break_param' :
                        data_array.attrs.get('slope_break_param',
                            None)} if
                        data_array.attrs.get('slope_break_param',
                            None) is not None else {}),
                    **({'min_depth' :
                        data_array.attrs.get('min_depth', None)}
                        if data_array.attrs.get('min_depth',
                            None) is not None else {})
                    })
        width = h_on_h_0/np.sqrt(3/4*height/h_on_h_0)
        normed_data_array = data_array/height
        normed_data_array.attrs = data_array.attrs
        data_array = normed_data_array

        # Did we calculate water velocities?
        try:
            velocity_filename = data_csv.find_filenames(load_prefix,
                    'Water-Velocities', parameters=data_array.attrs)
        except:
            # There were no velocity filenames
            continue
        else:
            # There was a velocity filenames

            # Extract data
            velocity_array = data_csv.load_data(velocity_filename, stack_coords=True)

            # Determine where on the wave the pre-breaking condition is met;
            # note that these final snapshots were chosen so that max(Froude) on
            # the wave was the pre-breaking criterion, so we only need to find
            # the location of the Froude maximum. And since Froude(x) is
            # proportional to u(x), we can just find the maximum of the water
            # velocity
            break_locations = interpolated_peak_coords(velocity_array,
                    num_peaks=1, dim_to_search='x/h',
                    periodic=velocity_array.attrs.get('periodic', True))
            # If a given condition never reaches breaking_slope, it will return
            # the first index; so replace these occurrences with np.nan
            break_locations = break_locations.where(break_locations !=
                    velocity_array['x/h'][0], np.nan)

            # We only care about the final time
            break_locations = break_locations[{'t*sqrt(g/h)':-1}]

            # Shift so that maximum is at x=0
            data_array = data_array.assign_coords({
                'x_break/h':data_array['x/h']-break_locations})
            data_array = data_array.swap_dims({'x/h':'x_break/h'})
            data_array = data_array.drop('x/h')

            # Scale x coordinate by width
            data_array = data_array.assign_coords({
                'x_break/L':data_array['x_break/h']/width})
            data_array = data_array.swap_dims({'x_break/h':'x_break/L'})
            data_array = data_array.drop('x_break/h')

            data_array_list.append(data_array)

    slope_val_unique_list = np.unique(slope_val_list)
    data_arrays_grouped_by_slope_list = []
    # Concat along P
    for slope_val in slope_val_unique_list:
        indices = np.where(slope_val_list == slope_val)[0]
        data_arrays_matching_slope_list = [data_array_list[index] for
                index in indices]
        P_val_matching_slope_list = [P_val_list[index] for index in
                indices]

        data_arrays_matching_slope = xr.concat(data_arrays_matching_slope_list,
                dim=xr.DataArray(P_val_matching_slope_list,
                name='P', dims='P'))
        data_arrays_grouped_by_slope_list.append(data_arrays_matching_slope)

    # Concat along slope
    all_data_arrays = xr.concat(data_arrays_grouped_by_slope_list,
            dim=xr.DataArray(slope_val_unique_list, name='slope',
                dims='slope'))

    # Transpose to put P coordinate at end; this makes plotting easier
    all_data_arrays = all_data_arrays.transpose()
    # Remove P parameter attribute
    all_data_arrays.attrs.pop('P', None)
    all_data_arrays.attrs.pop('slope', None)

    x_coordinate = 'x_break/L'

    # Select by slope and subtract unforced value
    for indx, slope in enumerate(all_data_arrays['slope']):
        data_arrays[indx,0] = all_data_arrays.sel({'slope':slope})
        data_arrays[indx,0] = data_arrays[indx,0].drop('slope')
        data_arrays[indx,0] = data_arrays[indx,0].sortby('P')

        # Interpolate
        data_arrays[indx,0] = data_arrays[indx,0].interpolate_na('x_break/L'
                ).reindex_like(data_arrays[indx,0].sel({'P':0}).dropna('x_break/L'))

        # Subtract P=0
        data_arrays[indx,0] = data_arrays[indx,0] - data_arrays[indx,0].sel({'P':0})

        data_arrays[indx,0].attrs = all_data_arrays.attrs
        data_arrays[indx,0].attrs['slope'] = round_sig_figs(slope.values,3)

    subplot_adjust_params={'left':0.17, 'right':0.745}

    ax_xlabel = r'Distance $(x-x_{{\text{{pb}}}})/L$'
    ax_ylabel = 'Normalized'+'\n'+r'tail $\zeta$'

    color_class = 'cyclic'

    ax_title = atleast_2d(np.array([r'Slope $\beta = {slope}$',
        r'Onshore Wind $P>0$', r'Offshore Wind $P<0$']))
    ax_title = r'Slope $\beta = {slope}$'

    fig = plot_snapshots_template(data_arrays, norm_by_wavelength=False,
            show_inflection_points=False, x_coordinate=x_coordinate,
            wind_arrows=False, ax_xlabel=ax_xlabel, ax_ylabel=ax_ylabel,
            ax_title=ax_title, show_title=True,
            plot_bathymetry=False, sort_lines=False, show_legend=False,
            adjust_ax_lims=False,
            color_class=color_class,
            subplot_adjust_params=subplot_adjust_params)

    ax = atleast_2d(fig.axes)
    for iy, ix in np.ndindex(ax.shape):
        # Zoom in on wave
        ax[iy,ix].set_xlim(-25,5)

        # Add legend
        lines = ax[iy,ix].get_lines()
        var = data_arrays[iy,ix].dims[-1]
        title = {'P' : r'Pressure magnitude'+'\n'+' '+ \
                r'$P /(\rho_w g L_0 \epsilon_0)$',
                'slope' : r'Slope $\beta$'}[var]
        bbox_to_anchor = {'P' : (0.875,0.7), 'slope' : (0.796,0.45)}[var]
        legend = fig.legend(lines,
                round_sig_figs(data_arrays[iy,ix].coords[var]),
                title=title, ncol=1, loc='upper center',
                bbox_to_anchor=bbox_to_anchor)

        # Set alignment in case provided legend_title is multilined
        legend.get_title().set_multialignment('center')

    texplot.savefig(fig,save_prefix+'Breaking-Wave-Shape-Difference')

    # Plot thumbnail of beta=0.01
    data_array = np.empty((1,1),dtype=object)
    data_array[0] = data_arrays[0]
    fig = plot_snapshots_template(data_array, norm_by_wavelength=False,
            show_inflection_points=False,
            x_coordinate=x_coordinate,
            wind_arrows=False,
            ax_title='',
            ax_xlabel='',
            ax_ylabel='',
            plot_bathymetry=False,
            show_legend=False,
            sort_lines=False,
            adjust_ax_lims=False,
            color_class=color_class,
            subplot_adjust_params=subplot_adjust_params)

    fig_size_cm = np.array([2.4,2])
    fig_size_in = fig_size_cm/2.54
    fig.set_size_inches(fig_size_in)

    # Zoom in on wave
    for ax in fig.axes:
        ax.set_xlim([-25,3])
        ax.axis('off')
        lines = ax.get_lines()
        for line in lines:
            line.set_linestyle('-')

    fig.set_tight_layout({'pad':0.1})

    texplot.savefig(fig,save_prefix+'Breaking-Wave-Shape-Difference-Thumbnail')

def plot_slope_maximums(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Slope-Maximums'

    # Remove 'P' parameter
    kwargs.pop('P', None)

    filenames = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type' : 'solitary', **kwargs},
            allow_multiple_files=True)

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((1,1),dtype=object)

    data_array_list = []
    P_val_list = []
    for filename in filenames:
        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=False)

        P_val = float(data_array.attrs['P'])

        P_val_list.append(P_val)
        data_array = data_array.to_array()
        data_array = data_array.drop_vars('variable')
        data_array = data_array.squeeze()
        data_array_list.append(data_array)

    data_arrays[0,0] = xr.concat(data_array_list,
            dim=xr.DataArray(P_val_list, name='P', dims='P'))
    # Transpose to put P coordinate at end; this makes plotting easier
    data_arrays[0,0] = data_arrays[0,0].transpose()
    # Remove P parameter attribute
    data_arrays[0,0].attrs.pop('P', None)

    fig = plot_max_slopes_template(data_arrays, ax_title=None,
            plot_bathymetry=True)

    texplot.savefig(fig,save_prefix+'Max-Slopes')

def plot_froude_dependence(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Froude-Dependence'

    filename = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type' : 'solitary', **kwargs},
            allow_multiple_files=False)

    # Extract data
    data_array = data_csv.load_data(filename, stack_coords=False)

    # Arrange data and parameters into 1d array for plotting
    data_arrays = np.empty((1,1),dtype=object)
    data_arrays[0,0] = data_array

    fig = plot_froude_dependence_template(data_arrays,
            ax_title=None)

    texplot.savefig(fig,save_prefix+'Froude-Dependence')

def plot_break_locations(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Water-Velocities'

    # Remove 'P' parameter
    kwargs.pop('P', None)

    # Remove slope parameter
    kwargs.pop('slope', None)

    filenames = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type' : 'solitary', **kwargs},
            allow_multiple_files=True)

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((1,1),dtype=object)

    data_array_list = []
    P_val_list = []
    slope_val_list = []
    for filename in filenames:
        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        if not data_array.attrs.get('prebreaking',False):
            # Don't add to the array if it hasn't broken
            continue

        P_val_list.append(data_array.attrs['P'])
        slope_val_list.append(data_array.attrs['slope'])

        # We already trimmed the results to pre-breaking, so take the
        # final time
        data_array = data_array[{'t*sqrt(g/h)':-1}]
        data_array = data_array.drop('t*sqrt(g/h)')

        data_array_list.append(data_array)

    slope_val_unique_list = np.unique(slope_val_list)
    data_arrays_grouped_by_slope_list = []
    # Concat along P
    for slope_val in slope_val_unique_list:
        indices = np.where(slope_val_list == slope_val)[0]
        data_arrays_matching_slope_list = [data_array_list[index] for
                index in indices]
        P_val_matching_slope_list = [P_val_list[index] for index in
                indices]

        data_arrays_matching_slope = xr.concat(data_arrays_matching_slope_list,
                dim=xr.DataArray(P_val_matching_slope_list,
                name='P', dims='P'))
        data_arrays_grouped_by_slope_list.append(data_arrays_matching_slope)

    # Concat along slope
    data_arrays[0,0] = xr.concat(data_arrays_grouped_by_slope_list,
            dim=xr.DataArray(slope_val_unique_list, name='slope',
                dims='slope'))
    # Interpolate since the different slopes have different x-coordinates
    data_arrays[0,0] = data_arrays[0,0].interpolate_na('x/h', method='linear')

    # Transpose to put P coordinate at end; this makes plotting easier
    data_arrays[0,0] = data_arrays[0,0].transpose()
    # Remove P parameter attribute
    data_arrays[0,0].attrs.pop('P', None)
    data_arrays[0,0].attrs.pop('slope', None)

    # Determine where on the wave the pre-breaking condition is met;
    # note that these final snapshots were chosen so that max(Froude) on
    # the wave was the pre-breaking criterion, so we only need to find
    # the location of the Froude maximum. And since Froude(x) is
    # proportional to u(x), we can just find the maximum of the water
    # velocity
    break_locations = interpolated_peak_coords(data_arrays[0,0],
            num_peaks=1, dim_to_search='x/h',
            periodic=data_arrays[0,0].attrs.get('periodic', True))
    # If a given condition never reaches breaking_slope, it will return
    # the first index; so replace these occurrences with np.nan
    break_locations = break_locations.where(break_locations !=
            data_arrays[0,0]['x/h'][0], np.nan)

    # Calculate the shoreline by assuming the local slope is constant
    shoreline = xr.apply_ufunc(depth,
            break_locations*np.sqrt(data_arrays[0,0].attrs['mu']),
            break_locations['slope'],
            kwargs={'mu' : data_arrays[0,0].attrs['mu'],
                'mirror_domain_boundary' : data_arrays[0,0].attrs.get('mirror_domain_boundary', None),
                **({'shelf_break' :
                    data_arrays[0,0].attrs.get('shelf_break',
                        None)} if
                    data_arrays[0,0].attrs.get('shelf_break',
                        None) is not None else {}),
                **({'slope_break_param' :
                    data_arrays[0,0].attrs.get('slope_break_param',
                        None)} if
                    data_arrays[0,0].attrs.get('slope_break_param',
                        None) is not None else {}),
                **({'min_depth' :
                    data_arrays[0,0].attrs.get('min_depth', None)}
                    if data_arrays[0,0].attrs.get('min_depth',
                        None) is not None else {})
                },
            vectorize=True)\
    / xr.apply_ufunc(depth_deriv,
            break_locations*np.sqrt(data_arrays[0,0].attrs['mu']),
            break_locations['slope'],
            kwargs={'mu' : data_arrays[0,0].attrs['mu'],
                'mirror_domain_boundary' : data_arrays[0,0].attrs.get('mirror_domain_boundary', None),
                **({'shelf_break' :
                    data_arrays[0,0].attrs.get('shelf_break',
                        None)} if
                    data_arrays[0,0].attrs.get('shelf_break',
                        None) is not None else {}),
                **({'slope_break_param' :
                    data_arrays[0,0].attrs.get('slope_break_param',
                        None)} if
                    data_arrays[0,0].attrs.get('slope_break_param',
                        None) is not None else {}),
                **({'min_depth' :
                    data_arrays[0,0].attrs.get('min_depth', None)}
                    if data_arrays[0,0].attrs.get('min_depth',
                        None) is not None else {})
                },
            vectorize=True)\
    / np.sqrt(data_arrays[0,0].attrs['mu'])

    # Calculate surfzone width
    surfzone_width = break_locations-shoreline.sel({'P':0})
    fractional_surfzone_width_change = (surfzone_width -
            surfzone_width.sel({'P':0}))/surfzone_width.sel({'P':0})

    attrs = data_arrays[0,0].attrs

    data_arrays[0,0] = fractional_surfzone_width_change

    data_arrays[0,0].attrs = attrs

    print('Normalized change in sz-width for P=-0.05 for beta=0.1: '+\
            str(data_arrays[0,0].sel({'slope':0.01},method='nearest').sel({'P':-0.05}).values))
    residuals = data_arrays[0,0].polyfit('P', 1, full=True)['polyfit_residuals']
    print('Residuals for linear fit of pre-breaking distance from '+\
            'shore vs P: '+str(residuals.values))
    smallest_slope = data_arrays[0,0].sel({'slope':0.01},method='nearest')
    change = np.abs(smallest_slope.sel({'P':-0.05})) - np.abs(smallest_slope.sel({'P':0.05}))
    fractional_change = change/np.abs(smallest_slope.sel({'P':0.05}))
    print('Percent change in sz-width from P=0.05 and P=-0.05 for beta=0.1: '+\
            str(fractional_change.values))

    color_class = 'sequential'

    fig = plot_break_locations_template(data_arrays,
            legend_loc='right',
            bbox_to_anchor_legend=(0.89,0.58),
            color_class=color_class,
            )

    ax = atleast_2d(fig.axes).reshape(data_arrays.shape)
    for iy, ix in np.ndindex(ax.shape):
        # Enable grid lines
        ax[iy,ix].grid()
        ax[iy,ix].set_axisbelow(True)
        ax[iy,ix].set_aspect(0.6)

    # Adjust figure height
    figsize = fig.get_size_inches()
    fig.set_size_inches(np.array([figsize[0],0.5*figsize[0]]))

    texplot.savefig(fig,save_prefix+'Break-Locations')

def plot_break_locations_U(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Water-Velocities'

    # Remove 'P' parameter
    kwargs.pop('P', None)

    # Remove slope parameter
    kwargs.pop('slope', None)

    filenames = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type' : 'solitary', **kwargs},
            allow_multiple_files=True)

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((1,1),dtype=object)

    data_array_list = []
    P_val_list = []
    slope_val_list = []
    for filename in filenames:
        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        if not data_array.attrs.get('prebreaking',False):
            # Don't add to the array if it hasn't broken
            continue

        # We already trimmed the results to pre-breaking, so take the
        # final time
        data_array = data_array[{'t*sqrt(g/h)':-1}]
        data_array = data_array.drop('t*sqrt(g/h)')

        # Change x-coordinate from P to U
        rho_a_on_rho_w = 1.225e-3
        mu_0 = data_array.attrs['mu']
        peak_location = data_array.idxmax(dim='x/h')
        h_peak_on_h_0 = xr.apply_ufunc(depth,
                            data_array.sel({'x/h':peak_location})['x/h']*np.sqrt(data_array.attrs['mu']),
                            kwargs={
                            'slope' : data_array.attrs['slope'],
                            'mu' : data_array.attrs['mu'],
                            'mirror_domain_boundary' :
                                data_array.attrs.get('mirror_domain_boundary', None),
                            **({'shelf_break' :
                                data_array.attrs.get('shelf_break',
                                    None)} if
                                data_array.attrs.get('shelf_break',
                                    None) is not None else {}),
                            **({'slope_break_param' :
                                data_array.attrs.get('slope_break_param',
                                    None)} if
                                data_array.attrs.get('slope_break_param',
                                    None) is not None else {}),
                            **({'min_depth' :
                                data_array.attrs.get('min_depth', None)}
                                if data_array.attrs.get('min_depth',
                                    None) is not None else {})
                            },
                            vectorize=True)
        eps_on_eps_0 = data_array.max(dim='x/h')/h_peak_on_h_0/\
                (data_array.attrs['eps']*data_array.attrs.get('height',1))
        mu = mu_0*eps_on_eps_0

        U_on_c = (1+np.sqrt(1/5*np.abs(data_array.attrs['P'])\
                        /rho_a_on_rho_w*2/4.91/np.sqrt(mu_0)/eps_on_eps_0/h_peak_on_h_0)\
                        *np.sign(data_array.attrs['P']))/np.sqrt(h_peak_on_h_0)

        P_val_list.append(U_on_c)
        slope_val_list.append(data_array.attrs['slope'])

        data_array_list.append(data_array)

    slope_val_unique_list = np.unique(slope_val_list)
    data_arrays_grouped_by_slope_list = []
    # Concat along P
    for slope_val in slope_val_unique_list:
        indices = np.where(slope_val_list == slope_val)[0]
        data_arrays_matching_slope_list = [data_array_list[index] for
                index in indices]
        P_val_matching_slope_list = [P_val_list[index] for index in
                indices]

        data_arrays_matching_slope = xr.concat(data_arrays_matching_slope_list,
                dim=xr.DataArray(P_val_matching_slope_list,
                name='U/c', dims='U/c'))
        data_arrays_grouped_by_slope_list.append(data_arrays_matching_slope)

    # Concat along slope
    data_arrays[0,0] = xr.concat(data_arrays_grouped_by_slope_list,
            dim=xr.DataArray(slope_val_unique_list, name='slope',
                dims='slope'))
    # Interpolate since the different slopes have different x-coordinates
    data_arrays[0,0] = data_arrays[0,0].interpolate_na('x/h', method='linear')

    # Transpose to put P coordinate at end; this makes plotting easier
    data_arrays[0,0] = data_arrays[0,0].transpose()
    # Remove P parameter attribute
    data_arrays[0,0].attrs.pop('P', None)
    data_arrays[0,0].attrs.pop('slope', None)

    # Determine where on the wave the pre-breaking condition is met;
    # note that these final snapshots were chosen so that max(Froude) on
    # the wave was the pre-breaking criterion, so we only need to find
    # the location of the Froude maximum. And since Froude(x) is
    # proportional to u(x), we can just find the maximum of the water
    # velocity
    break_locations = interpolated_peak_coords(data_arrays[0,0],
            num_peaks=1, dim_to_search='x/h',
            periodic=data_arrays[0,0].attrs.get('periodic', True))
    # If a given condition never reaches breaking_slope, it will return
    # the first index; so replace these occurrences with np.nan
    break_locations = break_locations.where(break_locations !=
            data_arrays[0,0]['x/h'][0], np.nan)

    # Calculate the shoreline by assuming the local slope is constant
    shoreline = xr.apply_ufunc(depth,
            break_locations*np.sqrt(data_arrays[0,0].attrs['mu']),
            break_locations['slope'],
            kwargs={'mu' : data_arrays[0,0].attrs['mu'],
                'mirror_domain_boundary' : data_arrays[0,0].attrs.get('mirror_domain_boundary', None),
                **({'shelf_break' :
                    data_arrays[0,0].attrs.get('shelf_break',
                        None)} if
                    data_arrays[0,0].attrs.get('shelf_break',
                        None) is not None else {}),
                **({'slope_break_param' :
                    data_arrays[0,0].attrs.get('slope_break_param',
                        None)} if
                    data_arrays[0,0].attrs.get('slope_break_param',
                        None) is not None else {}),
                **({'min_depth' :
                    data_arrays[0,0].attrs.get('min_depth', None)}
                    if data_arrays[0,0].attrs.get('min_depth',
                        None) is not None else {})
                },
            vectorize=True)\
    / xr.apply_ufunc(depth_deriv,
            break_locations*np.sqrt(data_arrays[0,0].attrs['mu']),
            break_locations['slope'],
            kwargs={'mu' : data_arrays[0,0].attrs['mu'],
                'mirror_domain_boundary' : data_arrays[0,0].attrs.get('mirror_domain_boundary', None),
                **({'shelf_break' :
                    data_arrays[0,0].attrs.get('shelf_break',
                        None)} if
                    data_arrays[0,0].attrs.get('shelf_break',
                        None) is not None else {}),
                **({'slope_break_param' :
                    data_arrays[0,0].attrs.get('slope_break_param',
                        None)} if
                    data_arrays[0,0].attrs.get('slope_break_param',
                        None) is not None else {}),
                **({'min_depth' :
                    data_arrays[0,0].attrs.get('min_depth', None)}
                    if data_arrays[0,0].attrs.get('min_depth',
                        None) is not None else {})
                },
            vectorize=True)\
    / np.sqrt(data_arrays[0,0].attrs['mu'])

    # Calculate surfzone width
    # Interpolate the nan's otherwise the sel will return nan
    shoreline = shoreline.sortby('U/c')
    surfzone_width = break_locations-shoreline.interpolate_na('U/c', method='linear').sel({'U/c':0}, method='nearest')
    surfzone_width = surfzone_width.sortby('U/c')
    fractional_surfzone_width_change = (surfzone_width -
            surfzone_width.interpolate_na('U/c', method='linear').sel({'U/c':0},
                method='nearest'))/surfzone_width.interpolate_na('U/c', method='linear').sel({'U/c':0},
                method='nearest')

    attrs = data_arrays[0,0].attrs

    data_arrays[0,0] = fractional_surfzone_width_change

    # Change the name of U/c to P since our plotter can't handle
    # subplots with different x_coordinate names. However, it still
    # represents U/c
    data_arrays[0,0] = data_arrays[0,0].rename({'U/c':'P'})

    data_arrays[0,0].attrs = attrs

    ax_xlabel = r'Wind speed $U/\sqrt{{g h(x_{{\text{{pb}}}})}}$'
    ax_ylabel = r'Change in pre-breaking'+'\n'+'zone width'+'\n'+\
            r'$\Delta \Lpz/'+\
            r'(\eval{{\Lpz}}_{{U=0}})$'

    color_class = 'sequential'

    fig = plot_break_locations_template(data_arrays,
            ax_xlabel = ax_xlabel,
            ax_ylabel = ax_ylabel,
            legend_loc='right',
            bbox_to_anchor_legend=(0.89,0.58),
            sharex=False,
            color_class=color_class,
            )

    ax = atleast_2d(fig.axes).reshape(data_arrays.shape)
    for iy, ix in np.ndindex(ax.shape):
        # Enable grid lines
        ax[iy,ix].grid()
        ax[iy,ix].set_axisbelow(True)
        ax[iy,ix].set_aspect(35)

    # Adjust figure height
    figsize = fig.get_size_inches()
    fig.set_size_inches(np.array([figsize[0],0.5*figsize[0]]))

    texplot.savefig(fig,save_prefix+'Break-Locations-U')

def plot_break_locations_falk(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Water-Velocities'

    # Remove 'P' parameter
    kwargs.pop('P', None)

    # Remove slope parameter
    kwargs.pop('slope', None)

    filenames = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type' : 'solitary', **kwargs},
            allow_multiple_files=True)

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((1,1),dtype=object)

    data_array_list = []
    P_val_list = []
    slope_val_list = []
    for filename in filenames:
        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        if not data_array.attrs.get('prebreaking',False):
            # Don't add to the array if it hasn't broken
            continue

        P_val_list.append(data_array.attrs['P'])
        slope_val_list.append(data_array.attrs['slope'])

        # We already trimmed the results to pre-breaking, so take the
        # final time
        data_array = data_array[{'t*sqrt(g/h)':-1}]
        data_array = data_array.drop('t*sqrt(g/h)')

        data_array_list.append(data_array)

    slope_val_unique_list = np.unique(slope_val_list)
    data_arrays_grouped_by_slope_list = []
    # Concat along P
    for slope_val in slope_val_unique_list:
        indices = np.where(slope_val_list == slope_val)[0]
        data_arrays_matching_slope_list = [data_array_list[index] for
                index in indices]
        P_val_matching_slope_list = [P_val_list[index] for index in
                indices]

        data_arrays_matching_slope = xr.concat(data_arrays_matching_slope_list,
                dim=xr.DataArray(P_val_matching_slope_list,
                name='P', dims='P'))
        data_arrays_grouped_by_slope_list.append(data_arrays_matching_slope)

    # Concat along slope
    data_arrays[0,0] = xr.concat(data_arrays_grouped_by_slope_list,
            dim=xr.DataArray(slope_val_unique_list, name='slope',
                dims='slope'))
    # Interpolate since the different slopes have different x-coordinates
    data_arrays[0,0] = data_arrays[0,0].interpolate_na('x/h', method='linear')

    # Transpose to put P coordinate at end; this makes plotting easier
    data_arrays[0,0] = data_arrays[0,0].transpose()
    # Remove P parameter attribute
    data_arrays[0,0].attrs.pop('P', None)
    data_arrays[0,0].attrs.pop('slope', None)

    # Determine where on the wave the pre-breaking condition is met;
    # note that these final snapshots were chosen so that max(Froude) on
    # the wave was the pre-breaking criterion, so we only need to find
    # the location of the Froude maximum. And since Froude(x) is
    # proportional to u(x), we can just find the maximum of the water
    # velocity
    break_locations = interpolated_peak_coords(data_arrays[0,0],
            num_peaks=1, dim_to_search='x/h',
            periodic=data_arrays[0,0].attrs.get('periodic', True))
    # If a given condition never reaches breaking_slope, it will return
    # the first index; so replace these occurrences with np.nan
    break_locations = break_locations.where(break_locations !=
            data_arrays[0,0]['x/h'][0], np.nan)
    centered_break_locations = break_locations - break_locations.sel({'P':0})
    centered_break_locations.attrs = data_arrays[0,0].attrs

    # Calculate the shoreline by assuming the local slope is constant
    shoreline = xr.apply_ufunc(depth,
            break_locations*np.sqrt(data_arrays[0,0].attrs['mu']),
            break_locations['slope'],
            kwargs={'mu' : data_arrays[0,0].attrs['mu'],
                'mirror_domain_boundary' : data_arrays[0,0].attrs.get('mirror_domain_boundary', None),
                **({'shelf_break' :
                    data_arrays[0,0].attrs.get('shelf_break',
                        None)} if
                    data_arrays[0,0].attrs.get('shelf_break',
                        None) is not None else {}),
                **({'slope_break_param' :
                    data_arrays[0,0].attrs.get('slope_break_param',
                        None)} if
                    data_arrays[0,0].attrs.get('slope_break_param',
                        None) is not None else {}),
                **({'min_depth' :
                    data_arrays[0,0].attrs.get('min_depth', None)}
                    if data_arrays[0,0].attrs.get('min_depth',
                        None) is not None else {})
                },
            vectorize=True)\
    / xr.apply_ufunc(depth_deriv,
            break_locations*np.sqrt(data_arrays[0,0].attrs['mu']),
            break_locations['slope'],
            kwargs={'mu' : data_arrays[0,0].attrs['mu'],
                'mirror_domain_boundary' : data_arrays[0,0].attrs.get('mirror_domain_boundary', None),
                **({'shelf_break' :
                    data_arrays[0,0].attrs.get('shelf_break',
                        None)} if
                    data_arrays[0,0].attrs.get('shelf_break',
                        None) is not None else {}),
                **({'slope_break_param' :
                    data_arrays[0,0].attrs.get('slope_break_param',
                        None)} if
                    data_arrays[0,0].attrs.get('slope_break_param',
                        None) is not None else {}),
                **({'min_depth' :
                    data_arrays[0,0].attrs.get('min_depth', None)}
                    if data_arrays[0,0].attrs.get('min_depth',
                        None) is not None else {})
                },
            vectorize=True)\
    / np.sqrt(data_arrays[0,0].attrs['mu'])

    # Convert centered_break_location from
    # \Delta x_break/h_0
    # to
    # (\Delta x_break/h_0)/((x(h=0)-x_break)/h_0) = (\Delta x_break/h_0)/(x(h=0)-x_break)
    surfzone_width = shoreline-break_locations
    centered_break_locations = centered_break_locations/surfzone_width.sel({'P':0})

    centered_break_locations = -centered_break_locations
    centered_break_locations['P'] = -centered_break_locations['P']

    data_arrays[0,0] = centered_break_locations

    ax_xlabel = r'pressure magnitude $P /(\rho_w g L_0 \epsilon_0)$'
    ax_ylabel = r'non-dim breakpoint $\Delta x_{{\text{{b}}}}/x_{{\text{{b|nw}}}}$'
    ax_title = ''

    color_class = 'sequential'

    fig = plot_break_locations_template(data_arrays,
            legend_loc='lower right',
            bbox_to_anchor_legend=(0.975,0.15),
            title_pos=(0.15,1.09),
            ax_title=ax_title,
            ax_xlabel=ax_xlabel,
            ax_ylabel=ax_ylabel,
            color_class=color_class,
            )

    ax = atleast_2d(fig.axes)
    import matplotlib.ticker as pltticker
    loc = pltticker.MultipleLocator(0.1)
    for iy, ix in np.ndindex(ax.shape):
        # Change limits
        ax[iy,ix].set_xlim(-0.1,0.1)
        ax[iy,ix].set_ylim(-0.2,0.2)
        # Reverse axes
        ax[iy,ix].invert_yaxis()
        # Change tickers
        ax[iy,ix].xaxis.set_major_locator(loc)
        ax[iy,ix].yaxis.set_major_locator(loc)
        # Set aspect ratio
        ax[iy,ix].set_aspect(2/5)
        # Enable grid lines
        ax[iy,ix].grid()


    # Adjust figure height
    figsize = fig.get_size_inches()
    fig.set_size_inches(0.9*np.array([figsize[0],0.9*figsize[0]]))
    fig.subplots_adjust(top=0.95,bottom=0.1,right=0.98)

    texplot.savefig(fig,save_prefix+'Break-Locations-Falk')

def plot_break_depths(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Water-Velocities'

    # Remove 'P' parameter
    kwargs.pop('P', None)

    # Remove slope parameter
    kwargs.pop('slope', None)

    filenames = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type' : 'solitary', **kwargs},
            allow_multiple_files=True)

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((1,1),dtype=object)

    data_array_list = []
    P_val_list = []
    slope_val_list = []
    for filename in filenames:
        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        if not data_array.attrs.get('prebreaking',False):
            # Don't add to the array if it hasn't broken
            continue

        P_val_list.append(data_array.attrs['P'])
        slope_val_list.append(data_array.attrs['slope'])

        # We already trimmed the results to pre-breaking, so take the
        # final time
        data_array = data_array[{'t*sqrt(g/h)':-1}]
        data_array = data_array.drop('t*sqrt(g/h)')

        data_array_list.append(data_array)

    slope_val_unique_list = np.unique(slope_val_list)
    data_arrays_grouped_by_slope_list = []
    # Concat along P
    for slope_val in slope_val_unique_list:
        indices = np.where(slope_val_list == slope_val)[0]
        data_arrays_matching_slope_list = [data_array_list[index] for
                index in indices]
        P_val_matching_slope_list = [P_val_list[index] for index in
                indices]

        data_arrays_matching_slope = xr.concat(data_arrays_matching_slope_list,
                dim=xr.DataArray(P_val_matching_slope_list,
                name='P', dims='P'))
        data_arrays_grouped_by_slope_list.append(data_arrays_matching_slope)

    # Concat along slope
    data_arrays[0,0] = xr.concat(data_arrays_grouped_by_slope_list,
            dim=xr.DataArray(slope_val_unique_list, name='slope',
                dims='slope'))
    # Interpolate since the different slopes have different x-coordinates
    data_arrays[0,0] = data_arrays[0,0].interpolate_na('x/h', method='linear')

    # Transpose to put P coordinate at end; this makes plotting easier
    data_arrays[0,0] = data_arrays[0,0].transpose()
    # Remove P parameter attribute
    data_arrays[0,0].attrs.pop('P', None)
    data_arrays[0,0].attrs.pop('slope', None)

    # Determine where on the wave the pre-breaking condition is met;
    # note that these final snapshots were chosen so that max(Froude) on
    # the wave was the pre-breaking criterion, so we only need to find
    # the location of the Froude maximum. And since Froude(x) is
    # proportional to u(x), we can just find the maximum of the water
    # velocity
    break_locations = interpolated_peak_coords(data_arrays[0,0],
            num_peaks=1, dim_to_search='x/h',
            periodic=data_arrays[0,0].attrs.get('periodic', True))
    # If a given condition never reaches breaking_slope, it will return
    # the first index; so replace these occurrences with np.nan
    break_locations = break_locations.where(break_locations !=
            data_arrays[0,0]['x/h'][0], np.nan)

    break_depths = xr.apply_ufunc(depth,
            break_locations*np.sqrt(data_arrays[0,0].attrs['mu']),
            break_locations['slope'],
            kwargs={'mu' : data_arrays[0,0].attrs['mu'],
                'mirror_domain_boundary' : data_arrays[0,0].attrs.get('mirror_domain_boundary', None),
                **({'shelf_break' :
                    data_arrays[0,0].attrs.get('shelf_break',
                        None)} if
                    data_arrays[0,0].attrs.get('shelf_break',
                        None) is not None else {}),
                **({'slope_break_param' :
                    data_arrays[0,0].attrs.get('slope_break_param',
                        None)} if
                    data_arrays[0,0].attrs.get('slope_break_param',
                        None) is not None else {}),
                **({'min_depth' :
                    data_arrays[0,0].attrs.get('min_depth', None)}
                    if data_arrays[0,0].attrs.get('min_depth',
                        None) is not None else {})
                },
            vectorize=True)

    temp = data_arrays[0,0].attrs
    data_arrays[0,0] = -break_depths
    data_arrays[0,0].attrs = temp

    ax_ylabel = r'Depth at breaking'+'\n'+r'$h(x_{{\text{{pb}}}})/h_0$'

    color_class = 'sequential'

    fig = plot_break_locations_template(data_arrays,
            ax_ylabel=ax_ylabel,
            color_class=color_class,
            )

    texplot.savefig(fig,save_prefix+'Break-Depths')

    # Plot break depths
    print('Break depths: '+str(break_depths))
    print('Break depth range: '+str(break_depths.min().values)+' to '+ \
            str(break_depths.max().values))

    height_depth_ratio = data_arrays[0,0].attrs['breaking_froude']/np.sqrt(break_depths)
    print('Height-to-depth at pre-breaking: ' \
            +str(height_depth_ratio.min().values)+' to '\
            +str(height_depth_ratio.max().values))

    eps = data_arrays[0,0].attrs['eps']
    print('For eps='+str(eps)+', asymptotic range is '+str(eps**(3/2))+ \
            ' to '+str(eps**(1/2)))

def plot_break_depths_U(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Water-Velocities'

    # Remove 'P' parameter
    kwargs.pop('P', None)

    # Remove slope parameter
    kwargs.pop('slope', None)

    filenames = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type' : 'solitary', **kwargs},
            allow_multiple_files=True)

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((1,1),dtype=object)

    data_array_list = []
    P_val_list = []
    slope_val_list = []
    for filename in filenames:
        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        if not data_array.attrs.get('prebreaking',False):
            # Don't add to the array if it hasn't broken
            continue

        # We already trimmed the results to pre-breaking, so take the
        # final time
        data_array = data_array[{'t*sqrt(g/h)':-1}]
        data_array = data_array.drop('t*sqrt(g/h)')

        # Change x-coordinate from P to U
        rho_a_on_rho_w = 1.225e-3
        mu_0 = data_array.attrs['mu']
        peak_location = data_array.idxmax(dim='x/h')
        h_peak_on_h_0 = xr.apply_ufunc(depth,
                            data_array.sel({'x/h':peak_location})['x/h']*np.sqrt(data_array.attrs['mu']),
                            kwargs={
                            'slope' : data_array.attrs['slope'],
                            'mu' : data_array.attrs['mu'],
                            'mirror_domain_boundary' :
                                data_array.attrs.get('mirror_domain_boundary', None),
                            **({'shelf_break' :
                                data_array.attrs.get('shelf_break',
                                    None)} if
                                data_array.attrs.get('shelf_break',
                                    None) is not None else {}),
                            **({'slope_break_param' :
                                data_array.attrs.get('slope_break_param',
                                    None)} if
                                data_array.attrs.get('slope_break_param',
                                    None) is not None else {}),
                            **({'min_depth' :
                                data_array.attrs.get('min_depth', None)}
                                if data_array.attrs.get('min_depth',
                                    None) is not None else {})
                            },
                            vectorize=True)
        eps_on_eps_0 = data_array.max(dim='x/h')/h_peak_on_h_0/\
                (data_array.attrs['eps']*data_array.attrs.get('height',1))
        mu = mu_0*eps_on_eps_0

        U_on_c = (1+np.sqrt(1/5*np.abs(data_array.attrs['P'])\
                        /rho_a_on_rho_w*2/4.91/np.sqrt(mu_0)/eps_on_eps_0/h_peak_on_h_0)\
                        *np.sign(data_array.attrs['P']))/np.sqrt(h_peak_on_h_0)

        P_val_list.append(U_on_c)
        slope_val_list.append(data_array.attrs['slope'])

        data_array_list.append(data_array)

    slope_val_unique_list = np.unique(slope_val_list)
    data_arrays_grouped_by_slope_list = []
    # Concat along P
    for slope_val in slope_val_unique_list:
        indices = np.where(slope_val_list == slope_val)[0]
        data_arrays_matching_slope_list = [data_array_list[index] for
                index in indices]
        P_val_matching_slope_list = [P_val_list[index] for index in
                indices]

        data_arrays_matching_slope = xr.concat(data_arrays_matching_slope_list,
                dim=xr.DataArray(P_val_matching_slope_list,
                name='U/c', dims='U/c'))
        data_arrays_grouped_by_slope_list.append(data_arrays_matching_slope)

    # Concat along slope
    data_arrays[0,0] = xr.concat(data_arrays_grouped_by_slope_list,
            dim=xr.DataArray(slope_val_unique_list, name='slope',
                dims='slope'))
    # Interpolate since the different slopes have different x-coordinates
    data_arrays[0,0] = data_arrays[0,0].interpolate_na('x/h', method='linear')

    # Transpose to put P coordinate at end; this makes plotting easier
    data_arrays[0,0] = data_arrays[0,0].transpose()
    # Remove P parameter attribute
    data_arrays[0,0].attrs.pop('P', None)
    data_arrays[0,0].attrs.pop('slope', None)

    # Determine where on the wave the pre-breaking condition is met;
    # note that these final snapshots were chosen so that max(Froude) on
    # the wave was the pre-breaking criterion, so we only need to find
    # the location of the Froude maximum. And since Froude(x) is
    # proportional to u(x), we can just find the maximum of the water
    # velocity
    break_locations = interpolated_peak_coords(data_arrays[0,0],
            num_peaks=1, dim_to_search='x/h',
            periodic=data_arrays[0,0].attrs.get('periodic', True))
    # If a given condition never reaches breaking_slope, it will return
    # the first index; so replace these occurrences with np.nan
    break_locations = break_locations.where(break_locations !=
            data_arrays[0,0]['x/h'][0], np.nan)

    break_depths = xr.apply_ufunc(depth,
            break_locations*np.sqrt(data_arrays[0,0].attrs['mu']),
            break_locations['slope'],
            kwargs={'mu' : data_arrays[0,0].attrs['mu'],
                'mirror_domain_boundary' : data_arrays[0,0].attrs.get('mirror_domain_boundary', None),
                **({'shelf_break' :
                    data_arrays[0,0].attrs.get('shelf_break',
                        None)} if
                    data_arrays[0,0].attrs.get('shelf_break',
                        None) is not None else {}),
                **({'slope_break_param' :
                    data_arrays[0,0].attrs.get('slope_break_param',
                        None)} if
                    data_arrays[0,0].attrs.get('slope_break_param',
                        None) is not None else {}),
                **({'min_depth' :
                    data_arrays[0,0].attrs.get('min_depth', None)}
                    if data_arrays[0,0].attrs.get('min_depth',
                        None) is not None else {})
                },
            vectorize=True)

    data_arrays[0,0] = -break_depths

    # Change the name of U/c to P since our plotter can't handle
    # subplots with different x_coordinate names. However, it still
    # represents U/c
    data_arrays[0,0] = data_arrays[0,0].rename({'U/c':'P'})

    ax_ylabel = r'Depth at breaking'+'\n'+r'$h(x_{{\text{{pb}}}})/h_0$'
    ax_xlabel = r'Wind speed $U/\sqrt{{g h(x_{{\text{{pb}}}})}}$'

    color_class = 'sequential'

    fig = plot_break_locations_template(data_arrays,
            ax_xlabel=ax_xlabel,
            ax_ylabel=ax_ylabel,
            color_class=color_class,
            )

    texplot.savefig(fig,save_prefix+'Break-Depths-U')

def plot_break_height_to_depths(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Water-Velocities'

    # Remove 'P' parameter
    kwargs.pop('P', None)

    # Remove slope parameter
    kwargs.pop('slope', None)

    filenames = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type' : 'solitary', **kwargs},
            allow_multiple_files=True)

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((1,1),dtype=object)

    data_array_list = []
    P_val_list = []
    slope_val_list = []
    for filename in filenames:
        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        if not data_array.attrs.get('prebreaking',False):
            # Don't add to the array if it hasn't broken
            continue

        P_val_list.append(data_array.attrs['P'])
        slope_val_list.append(data_array.attrs['slope'])

        # We already trimmed the results to pre-breaking, so take the
        # final time
        data_array = data_array[{'t*sqrt(g/h)':-1}]
        data_array = data_array.drop('t*sqrt(g/h)')

        data_array_list.append(data_array)

    slope_val_unique_list = np.unique(slope_val_list)
    data_arrays_grouped_by_slope_list = []
    # Concat along P
    for slope_val in slope_val_unique_list:
        indices = np.where(slope_val_list == slope_val)[0]
        data_arrays_matching_slope_list = [data_array_list[index] for
                index in indices]
        P_val_matching_slope_list = [P_val_list[index] for index in
                indices]

        data_arrays_matching_slope = xr.concat(data_arrays_matching_slope_list,
                dim=xr.DataArray(P_val_matching_slope_list,
                name='P', dims='P'))
        data_arrays_grouped_by_slope_list.append(data_arrays_matching_slope)

    # Concat along slope
    data_arrays[0,0] = xr.concat(data_arrays_grouped_by_slope_list,
            dim=xr.DataArray(slope_val_unique_list, name='slope',
                dims='slope'))

    # Transpose to put P coordinate at end; this makes plotting easier
    data_arrays[0,0] = data_arrays[0,0].transpose()
    # Remove P parameter attribute
    data_arrays[0,0].attrs.pop('P', None)
    data_arrays[0,0].attrs.pop('slope', None)

    # Determine where on the wave the pre-breaking condition is met;
    # note that these final snapshots were chosen so that max(Froude) on
    # the wave was the pre-breaking criterion, so we only need to find
    # the location of the Froude maximum. And since Froude(x) is
    # proportional to u(x), we can just find the maximum of the water
    # velocity
    break_locations = data_arrays[0,0].idxmax(dim='x/h')
    # If a given condition never reaches breaking_slope, it will return
    # the first index; so replace these occurrences with np.nan
    break_locations = break_locations.where(break_locations !=
            data_arrays[0,0]['x/h'][0], np.nan)

    break_depths = -xr.apply_ufunc(depth,
            break_locations*np.sqrt(data_arrays[0,0].attrs['mu']),
            break_locations['slope'],
            kwargs={'mu' : data_arrays[0,0].attrs['mu'],
                'mirror_domain_boundary' : data_arrays[0,0].attrs.get('mirror_domain_boundary', None),
                **({'shelf_break' :
                    data_arrays[0,0].attrs.get('shelf_break',
                        None)} if
                    data_arrays[0,0].attrs.get('shelf_break',
                        None) is not None else {}),
                **({'slope_break_param' :
                    data_arrays[0,0].attrs.get('slope_break_param',
                        None)} if
                    data_arrays[0,0].attrs.get('slope_break_param',
                        None) is not None else {}),
                **({'min_depth' :
                    data_arrays[0,0].attrs.get('min_depth', None)}
                    if data_arrays[0,0].attrs.get('min_depth',
                        None) is not None else {})
                },
            vectorize=True)

    break_heights = data_arrays[0,0].sel({'x/h':break_locations})

    data_arrays[0,0] = break_heights/break_depths

    ax_ylabel = r'Pre-breaking height on'+'\n'+'pre-breaking depth'+'\n'+\
            r'$H(x_{{\text{{pb}}}})/h(x_{{\text{{pb}}}})$'

    color_class = 'sequential'

    fig = plot_break_locations_template(data_arrays,
            ax_ylabel=ax_ylabel,
            color_class=color_class,
            )

    texplot.savefig(fig,save_prefix+'Break-Height-to-Depths')

def plot_break_height_to_depths_U(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Water-Velocities'

    # Remove 'P' parameter
    kwargs.pop('P', None)

    # Remove slope parameter
    kwargs.pop('slope', None)

    filenames = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type' : 'solitary', **kwargs},
            allow_multiple_files=True)

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((1,1),dtype=object)

    data_array_list = []
    P_val_list = []
    slope_val_list = []
    for filename in filenames:
        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        if not data_array.attrs.get('prebreaking',False):
            # Don't add to the array if it hasn't broken
            continue

        # We already trimmed the results to pre-breaking, so take the
        # final time
        data_array = data_array[{'t*sqrt(g/h)':-1}]
        data_array = data_array.drop('t*sqrt(g/h)')

        # Change x-coordinate from P to U
        rho_a_on_rho_w = 1.225e-3
        mu_0 = data_array.attrs['mu']
        peak_location = data_array.idxmax(dim='x/h')
        h_peak_on_h_0 = xr.apply_ufunc(depth,
                            data_array.sel({'x/h':peak_location})['x/h']*np.sqrt(data_array.attrs['mu']),
                            kwargs={
                            'slope' : data_array.attrs['slope'],
                            'mu' : data_array.attrs['mu'],
                            'mirror_domain_boundary' :
                                data_array.attrs.get('mirror_domain_boundary', None),
                            **({'shelf_break' :
                                data_array.attrs.get('shelf_break',
                                    None)} if
                                data_array.attrs.get('shelf_break',
                                    None) is not None else {}),
                            **({'slope_break_param' :
                                data_array.attrs.get('slope_break_param',
                                    None)} if
                                data_array.attrs.get('slope_break_param',
                                    None) is not None else {}),
                            **({'min_depth' :
                                data_array.attrs.get('min_depth', None)}
                                if data_array.attrs.get('min_depth',
                                    None) is not None else {})
                            },
                            vectorize=True)
        eps_on_eps_0 = data_array.max(dim='x/h')/h_peak_on_h_0/\
                (data_array.attrs['eps']*data_array.attrs.get('height',1))
        mu = mu_0*eps_on_eps_0

        U_on_c = (1+np.sqrt(1/5*np.abs(data_array.attrs['P'])\
                        /rho_a_on_rho_w*2/4.91/np.sqrt(mu_0)/eps_on_eps_0/h_peak_on_h_0)\
                        *np.sign(data_array.attrs['P']))/np.sqrt(h_peak_on_h_0)

        P_val_list.append(U_on_c)
        slope_val_list.append(data_array.attrs['slope'])

        data_array_list.append(data_array)

    slope_val_unique_list = np.unique(slope_val_list)
    data_arrays_grouped_by_slope_list = []
    # Concat along P
    for slope_val in slope_val_unique_list:
        indices = np.where(slope_val_list == slope_val)[0]
        data_arrays_matching_slope_list = [data_array_list[index] for
                index in indices]
        P_val_matching_slope_list = [P_val_list[index] for index in
                indices]

        data_arrays_matching_slope = xr.concat(data_arrays_matching_slope_list,
                dim=xr.DataArray(P_val_matching_slope_list,
                name='U/c', dims='U/c'))
        data_arrays_grouped_by_slope_list.append(data_arrays_matching_slope)

    # Concat along slope
    data_arrays[0,0] = xr.concat(data_arrays_grouped_by_slope_list,
            dim=xr.DataArray(slope_val_unique_list, name='slope',
                dims='slope'))

    # Transpose to put P coordinate at end; this makes plotting easier
    data_arrays[0,0] = data_arrays[0,0].transpose()
    # Remove P parameter attribute
    data_arrays[0,0].attrs.pop('P', None)
    data_arrays[0,0].attrs.pop('slope', None)

    # Determine where on the wave the pre-breaking condition is met;
    # note that these final snapshots were chosen so that max(Froude) on
    # the wave was the pre-breaking criterion, so we only need to find
    # the location of the Froude maximum. And since Froude(x) is
    # proportional to u(x), we can just find the maximum of the water
    # velocity
    break_locations = data_arrays[0,0].idxmax(dim='x/h')
    # If a given condition never reaches breaking_slope, it will return
    # the first index; so replace these occurrences with np.nan
    break_locations = break_locations.where(break_locations !=
            data_arrays[0,0]['x/h'][0], np.nan)

    break_depths = -xr.apply_ufunc(depth,
            break_locations*np.sqrt(data_arrays[0,0].attrs['mu']),
            break_locations['slope'],
            kwargs={'mu' : data_arrays[0,0].attrs['mu'],
                'mirror_domain_boundary' : data_arrays[0,0].attrs.get('mirror_domain_boundary', None),
                **({'shelf_break' :
                    data_arrays[0,0].attrs.get('shelf_break',
                        None)} if
                    data_arrays[0,0].attrs.get('shelf_break',
                        None) is not None else {}),
                **({'slope_break_param' :
                    data_arrays[0,0].attrs.get('slope_break_param',
                        None)} if
                    data_arrays[0,0].attrs.get('slope_break_param',
                        None) is not None else {}),
                **({'min_depth' :
                    data_arrays[0,0].attrs.get('min_depth', None)}
                    if data_arrays[0,0].attrs.get('min_depth',
                        None) is not None else {})
                },
            vectorize=True)

    break_heights = data_arrays[0,0].sel({'x/h':break_locations},
            method='nearest')

    data_arrays[0,0] = break_heights/break_depths

    # Change the name of U/c to P since our plotter can't handle
    # subplots with different x_coordinate names. However, it still
    # represents U/c
    data_arrays[0,0] = data_arrays[0,0].rename({'U/c':'P'})

    ax_ylabel = r'Pre-breaking height on'+'\n'+'pre-breaking depth'+'\n'+\
            r'$H(x_{{\text{{pb}}}})/h(x_{{\text{{pb}}}})$'
    ax_xlabel = r'Wind speed $U/\sqrt{{g h(x_{{\text{{pb}}}})}}$'

    color_class = 'sequential'

    fig = plot_break_locations_template(data_arrays,
            ax_xlabel=ax_xlabel,
            ax_ylabel=ax_ylabel,
            color_class=color_class,
            )

    texplot.savefig(fig,save_prefix+'Break-Height-to-Depths-U')

def print_phase_speed_differences(load_prefix, save_prefix, *args, **kwargs):

    filename_base = 'Shape-Statistics'


    # Remove 'P' parameter
    kwargs.pop('P', None)

    # Remove 'slope' parameter
    kwargs.pop('slope', None)

    filenames = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type' : 'solitary', **kwargs},
            allow_multiple_files=True)

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((1,1),dtype=object)

    data_array_list = []
    P_val_list = []
    slope_val_list = []
    for filename in filenames:
        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=False)

        P_val_list.append(data_array.attrs['P'])
        slope_val_list.append(data_array.attrs['slope'])

        heights = data_array['max(eta)/h']

        depths = xr.apply_ufunc(depth,
            data_array['x/h']*np.sqrt(data_array.attrs['mu']),
            data_array.attrs['slope'],
            kwargs={'mu' : data_array.attrs['mu'],
                'mirror_domain_boundary' : data_array.attrs.get('mirror_domain_boundary', None),
                **({'shelf_break' :
                    data_array.attrs.get('shelf_break',
                        None)} if
                    data_array.attrs.get('shelf_break',
                        None) is not None else {}),
                **({'slope_break_param' :
                    data_array.attrs.get('slope_break_param',
                        None)} if
                    data_array.attrs.get('slope_break_param',
                        None) is not None else {}),
                **({'min_depth' :
                    data_array.attrs.get('min_depth', None)}
                    if data_array.attrs.get('min_depth',
                        None) is not None else {})
                },
            vectorize=True)

        c = np.sqrt(depths+heights)

        data_array_list.append(c)

    slope_val_unique_list = np.unique(slope_val_list)
    data_arrays_grouped_by_slope_list = []
    # Concat along P
    for slope_val in slope_val_unique_list:
        indices = np.where(slope_val_list == slope_val)[0]
        data_arrays_matching_slope_list = [data_array_list[index] for
                index in indices]
        P_val_matching_slope_list = [P_val_list[index] for index in
                indices]

        data_arrays_matching_slope = xr.concat(data_arrays_matching_slope_list,
                dim=xr.DataArray(P_val_matching_slope_list,
                name='P', dims='P'))
        data_arrays_grouped_by_slope_list.append(data_arrays_matching_slope)

    # Concat along slope
    data_arrays[0,0] = xr.concat(data_arrays_grouped_by_slope_list,
            dim=xr.DataArray(slope_val_unique_list, name='slope',
                dims='slope'))

    # Transpose to put P coordinate at end; this makes plotting easier
    data_arrays[0,0] = data_arrays[0,0].transpose()
    # Remove P parameter attribute
    data_arrays[0,0].attrs.pop('P', None)
    data_arrays[0,0].attrs.pop('slope', None)

    # Interpolate
    data_arrays[0,0] = data_arrays[0,0].interpolate_na('x/h', method='linear')

    interpolated_data = data_arrays[0,0].interpolate_na('x/h', method='linear')
    change_in_P = interpolated_data.max('P') - interpolated_data.min('P')
    change_in_P_ratio = change_in_P/interpolated_data.min('P')
    max_change_in_P_ratio = change_in_P_ratio.max('x/h')
    print(r'Largest percentage change in $c_{\text{adi}}$ between min_P and max_P: '+\
            str(max_change_in_P_ratio))

def print_time_steps(load_prefix, save_prefix, *args, **kwargs):

    filename_base = 'Snapshots'

    # Remove 'P' parameter
    kwargs.pop('P', None)

    # Remove 'slope' parameter
    kwargs.pop('slope', None)

    filenames = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type' : 'solitary', **kwargs},
            allow_multiple_files=True)

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((1,1),dtype=object)

    data_array_list = []
    P_val_list = []
    slope_val_list = []
    for filename in filenames:
        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)
        if not data_array.attrs.get('prebreaking',False):
            # Don't add to the array if it hasn't broken
            continue

        P_val_list.append(data_array.attrs['P'])
        slope_val_list.append(data_array.attrs['slope'])

        coords_names = ['slope', 'P']
        coords_dict = {k: np.atleast_1d(data_array.attrs[k]) for k in coords_names}

        times = xr.Dataset(data_vars = {
           'min_dt' : data_array.attrs['tStep_min'],
           'max_dt' : data_array.attrs['tStep_max'],
           'mean_dt' : data_array.attrs['tStep_mean'],
           'num_dt' : len(data_array['t*sqrt(g/h)']),
           'total_t' : data_array['t*sqrt(g/h)'].max()-data_array['t*sqrt(g/h)'].min(),
           },
           attrs=data_array.attrs)
        times = times.expand_dims(coords_names).assign_coords(coords_dict)

        data_array_list.append(times)

    slope_val_unique_list = np.unique(slope_val_list)
    data_arrays_grouped_by_slope_list = []
    # Concat along P
    for slope_val in slope_val_unique_list:
        indices = np.where(slope_val_list == slope_val)[0]
        data_arrays_matching_slope_list = [data_array_list[index] for
                index in indices]
        P_val_matching_slope_list = [P_val_list[index] for index in
                indices]

        data_arrays_matching_slope = xr.concat(data_arrays_matching_slope_list,
                dim=xr.DataArray(P_val_matching_slope_list,
                name='P', dims='P'))
        data_arrays_grouped_by_slope_list.append(data_arrays_matching_slope)

    # Concat along slope
    data_arrays[0,0] = xr.concat(data_arrays_grouped_by_slope_list,
            dim=xr.DataArray(slope_val_unique_list, name='slope',
                dims='slope'))

    # Transpose to put P coordinate at end; this makes plotting easier
    data_arrays[0,0] = data_arrays[0,0].transpose()
    # Remove P parameter attribute
    data_arrays[0,0].attrs.pop('P', None)
    data_arrays[0,0].attrs.pop('slope', None)

    print(r'Minimum time-step (t*sqrt(gh0)/L0): '
            +str(data_arrays[0,0]['min_dt'].min().data))
    print(r'Maximum time-step (t*sqrt(gh0)/L0): '
            +str(data_arrays[0,0]['max_dt'].max().data))
    print(r'Mean time-step (t*sqrt(gh0)/L0): '
            +str(data_arrays[0,0]['mean_dt'].mean().data))

def print_domain_widths(load_prefix, save_prefix, *args, **kwargs):

    filename_base = 'Snapshots'

    # Remove 'slope' parameter
    kwargs.pop('slope', None)

    filenames = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type' : 'solitary', **kwargs},
            allow_multiple_files=True)

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((1,1),dtype=object)

    data_array_list = []
    slope_val_list = []
    for filename in filenames:
        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)
        if not data_array.attrs.get('prebreaking',False):
            # Don't add to the array if it hasn't broken
            continue

        slope_val_list.append(data_array.attrs['slope'])

        coords_names = ['slope']
        coords_dict = {k: np.atleast_1d(data_array.attrs[k]) for k in coords_names}

        xLen,_,_ = get_var_stats(data_array, var='x/h',
                periodic=data_array.attrs.get('periodic', True))
        xLen = xLen*np.sqrt(data_array.attrs['mu'])

        widths = xr.DataArray(xLen, attrs=data_array.attrs)
        widths = widths.expand_dims(coords_names).assign_coords(coords_dict)

        data_array_list.append(widths)

    slope_val_unique_list = np.unique(slope_val_list)
    data_arrays_grouped_by_slope_list = []
    # Concat along slope
    data_arrays[0,0] = xr.concat(data_array_list,
            dim=xr.DataArray(slope_val_unique_list, name='slope',
                dims='slope'))

    # Transpose to put P coordinate at end; this makes plotting easier
    data_arrays[0,0] = data_arrays[0,0].transpose()
    # Remove P parameter attribute
    data_arrays[0,0].attrs.pop('slope', None)

    print(r'Minimum domain width (L/L_0): '
            +str(data_arrays[0,0].min().data))
    print(r'Minimum domain width (L/L_0): '
            +str(data_arrays[0,0].max().data))

def print_constant_coefficients(load_prefix, save_prefix, *args, **kwargs):
    P_on_eps = kwargs['P']
    eps = kwargs['eps']

    mu = 3/4*eps
    mu_on_eps = mu/eps

    P_on_mu = P_on_eps/mu_on_eps

    beta_min = 0.01
    beta_max = 0.025

    gamma_min = beta_min/np.sqrt(mu)
    gamma_max = beta_max/np.sqrt(mu)

    print('For P_0/eps_0=0 to '+str(P_on_eps)+' and eps_0='+str(eps)+', P_0/mu_0=' \
            '0 to '+str(P_on_mu))
    print('For beta='+str(beta_min)+' to '+str(beta_max)+' and eps_0='+str(eps) \
                    +', 6 gamma_0/mu_0=' +str(6*gamma_min/mu)+' to '+str(6*gamma_max/mu))
    print('For beta='+str(beta_min)+' to '+str(beta_max)+' and eps_0='+str(eps) \
                    +', gamma_0=' +str(gamma_min)+' to '+str(gamma_max))

def plot_shape_statistics_solitary(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Shape-Statistics'

    # Remove 'P' parameter
    kwargs.pop('P', None)

    filenames = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type' : 'solitary', **kwargs},
            allow_multiple_files=True)

    data_array_list = []
    P_val_list = []
    for filename in filenames:
        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=False)

        P_val = float(data_array.attrs['P'])

        P_val_list.append(P_val)

        # Did we calculate slopes?
        try:
            parameters = data_array.attrs
            # Round parameters to correct number of significant figures
            parameters = {k: round(v,3) if
                    isinstance(v,float) else v for k,v in
                    parameters.items()}
            # Ensure zeros are ints, not floats
            parameters = {k: 0 if v == 0 else v for k,v in
                    parameters.items()}

            slope_filename = data_csv.find_filenames(load_prefix,
                    'Slope-Statistics', parameters=parameters)
        except:
            pass
        else:
            # There was a slope filenames

            # Extract data
            slope_array = data_csv.load_data(slope_filename,
                    stack_coords=False)

            data_array['d(eta)/dx'] = np.maximum(
                    np.fabs(slope_array['max(eta)/h']),
                    np.fabs(slope_array['min(eta)/h']))

        data_array_list.append(data_array)

        if P_val == 0:
            # Show ratio of final unforced energy to initial unforced
            # energy
            energy_change = data_array['E/E_0'][{'x/h':-1}] \
                    / data_array['E/E_0'][{'x/h':0}]
            print('One minus ratio of final unforced energy to '+\
                    'initial energy:'+str(1-energy_change.values))

    # Arrange data and parameters into 1d array for plotting
    data_arrays = np.empty((1),dtype=object)
    data_arrays[0] = xr.concat(data_array_list, dim=xr.DataArray(P_val_list,
        name='P', dims='P'))
    # Transpose to put P coordinate at end; this makes plotting easier
    data_arrays[0] = data_arrays[0].transpose()
    # Remove P parameter attribute
    data_arrays[0].attrs.pop('P', None)

    fig = plot_shape_statistics_vs_time_template(data_arrays)

    texplot.savefig(fig,save_prefix+'Skew-Asymm')

def plot_shape_statistics_solitary_production(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Shape-Statistics'

    # Remove 'P' parameter
    kwargs.pop('P', None)

    filenames = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type' : 'solitary', **kwargs},
            allow_multiple_files=True)

    data_array_list = []
    P_val_list = []
    for filename in filenames:
        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=False)

        # Only save height
        data_array_new = data_array['max(eta)/h'].to_dataset()
        data_array_new.attrs = data_array.attrs
        data_array = data_array_new

        P_val = float(data_array.attrs['P'])

        P_val_list.append(P_val)

        parameters = data_array.attrs
        # Round parameters to correct number of significant figures
        parameters = {k: round(v,3) if
                isinstance(v,float) else v for k,v in
                parameters.items()}
        # Ensure zeros are ints, not floats
        parameters = {k: 0 if v == 0 else v for k,v in
                parameters.items()}

        # Did we calculate slopes?
        try:
            slope_filename = data_csv.find_filenames(load_prefix,
                    'Slope-Statistics', parameters=parameters)
        except:
            pass
        else:
            # There was a slope filenames

            # Extract data
            slope_array = data_csv.load_data(slope_filename,
                    stack_coords=False)

            slope_array = slope_array.interp_like(data_array, method='linear')
            data_array['d(eta)/dx'] = np.maximum(
                    np.fabs(slope_array['max(eta)/h']),
                    np.fabs(slope_array['min(eta)/h']))
        # Did we peak-location statistics?
        try:
            peak_location_filename = data_csv.find_filenames(load_prefix,
                    'Shape-Statistic-Peak-Locations', parameters=parameters)
        except:
            pass
        else:
            # There was a peak-location statistics filenames

            # Extract data
            peak_location_array = data_csv.load_data(peak_location_filename,
                    stack_coords=False)

            # Approximate x/h with x_peak/h
            peak_location_array = peak_location_array.assign_coords({'x/h': \
                    peak_location_array['x_peak/h']})
            peak_location_array = peak_location_array.swap_dims({'x_peak/h':'x/h'})
            peak_location_array = peak_location_array.drop('x_peak/h')

            peak_location_array = peak_location_array.interp_like(data_array, method='linear')
            data_array['skewness'] = peak_location_array['skewness']
            data_array['asymmetry'] = peak_location_array['asymmetry']
            data_array['x_fwhm/h'] = peak_location_array['x_fwhm/h']
        # Did we calculate Froude number?
        try:
            froude_filename = data_csv.find_filenames(load_prefix,
                    'Froude-Dependence', parameters=parameters)
        except:
            pass
        else:
            # There was a Froude number filenames

            # Extract data
            froude_array = data_csv.load_data(froude_filename,
                    stack_coords=False)

            froude_array = froude_array.interp_like(data_array, method='linear')

            data_array['froude'] = froude_array['total_froude']

        data_array_list.append(data_array)

    # Arrange data and parameters into 1d array for plotting
    data_arrays = np.empty((1),dtype=object)
    data_arrays[0] = xr.concat(data_array_list, dim=xr.DataArray(P_val_list,
        name='P', dims='P'))
    # Transpose to put P coordinate at end; this makes plotting easier
    data_arrays[0] = data_arrays[0].transpose()
    # Remove P parameter attribute
    data_arrays[0].attrs.pop('P', None)

    # Remove P = +/- 0.003125
    data_arrays[0] = data_arrays[0].where(np.abs(data_arrays[0]['P']) !=
        0.003125, drop=True)

    subplot_adjust_params = {'left' : 0.2, 'right' : 0.775}

    label_padding_horz = 0.3

    fig = plot_shape_statistics_vs_time_template(data_arrays,
            ax_title=None, plot_peak_speed=False,
            plot_max_height=False, plot_peak_time=False,
            plot_peak_speed_integrated=False, plot_inflection_points=False,
            plot_fwhm=False, plot_relative_fwhm=False,
            plot_fwhm_spatial=False,
            plot_skewness=False, plot_asymmetry=False,
            subplot_adjust_params=subplot_adjust_params,
            label_padding_horz=label_padding_horz)

    # Adjust figure height
    figsize = fig.get_size_inches()
    fig.set_size_inches([figsize[0],figsize[0]*0.9])

    ax = atleast_2d(fig.axes)
    for iy, ix in np.ndindex(ax.shape):
        # Add extra padding around lines to ensure edges are visible
        ax[iy,ix].margins(y=0.2,x=0.02)
        ax[iy,ix].autoscale()
    for ix in range(ax.shape[1]):
        ax[1,ix].set_ylim(bottom=0)
        ax[2,ix].set_ylim(bottom=0,top=0.17)
        ax[3,ix].set_ylim(bottom=3.6,top=5.2)
        ax[-1,ix].set_ylim(bottom=-1.1,top=0)
        ax[0,ix].set_xlim(left=-3)

    print('Initial Froude numbers: '+\
            str(data_arrays[0]['froude'].bfill('x/h')[{'x/h':0}].sortby('P').values))
    froude_num_eval_x_on_h = 20
    froude_ranges = data_arrays[0]['froude'].sel({'x/h':froude_num_eval_x_on_h }, \
            method='nearest')
    print('Froude number range at x/h='+str(froude_num_eval_x_on_h)+\
            ': '+str(froude_ranges.min().values)+'--'+\
            str(froude_ranges.max().values))
    relative_heights = data_arrays[0]['max(eta)/h(x)'].max('x/h')
    print('Prebreaking relative heights: '+\
            str(relative_heights.sortby('P').values))
    print('Offshore prebreaking relative height percentage change from onshore: '+\
            str((relative_heights.sel({'P':relative_heights['P'].min()})-\
            relative_heights.sel({'P':relative_heights['P'].max()}))/\
            relative_heights.sel({'P':relative_heights['P'].max()})))
    relative_height_changes = relative_heights - relative_heights.sel({'P':0})
    relative_height_fractional_changes = relative_height_changes/relative_heights.sel({'P':0})
    print('Prebreaking relative heights percentage changes from unforced: '+\
            str(relative_height_fractional_changes.sortby('P')))
    absolute_heights = data_arrays[0]['max(eta)/h'].max('x/h')
    absolute_height_changes = absolute_heights - absolute_heights.sel({'P':0})
    absolute_height_change_ratios = absolute_height_changes/absolute_heights.sel({'P':0})
    print('Ratio of absolute prebreaking height changes to unforced prebreaking height: '+\
            str(absolute_height_change_ratios.sortby('P')))
    max_slopes = data_arrays[0]['d(eta)/dx'].max('x/h')
    print('Prebreaking max slopes: '+\
            str(max_slopes.sortby('P').values))
    print('Offshore prebreaking max slope percentage change from onshore: '+\
            str((max_slopes.sel({'P':max_slopes['P'].min()})-\
            max_slopes.sel({'P':max_slopes['P'].max()}))/\
            max_slopes.sel({'P':max_slopes['P'].max()})))
    print('Initial L_W/h(x): '+\
            str(data_arrays[0]['x_fwhm/h(x)'].bfill('x/h')[{'x/h':0}].sortby('P').values))

    for var in ['max(eta)/h(x)','d(eta)/dx', 'x_fwhm/h(x)']:
        # Get first value
        initial_var = data_arrays[0][var].bfill('x/h')[{'x/h':0}]
        # Get change in last value
        change_var = (data_arrays[0][var] - initial_var).ffill('x/h')[{'x/h':-1}]
        change_var_ratio = \
                (change_var.sel({'P':change_var['P'].max()})-\
                change_var.sel({'P':change_var['P'].min()}))/\
                change_var.sel({'P':change_var['P'].min()})
        pretty_text = {
                'max(eta)/h(x)' : 'max relative height',
                'd(eta)/dx' : 'slope',
                'x_fwhm/h(x)' : 'L_W/h(x)'
                }[var]
        print('Percentage change of onshore change (from initial time)'+\
                ' to offshore change (from initial time): '+pretty_text+': '+\
                str(change_var_ratio.data))

    texplot.savefig(fig,save_prefix+'Skew-Asymm-Production')

def plot_shape_statistics_solitary_bulk(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Shape-Statistics'

    # Remove 'P' parameter
    kwargs.pop('P', None)

    filenames = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type' : 'solitary', **kwargs},
            allow_multiple_files=True)

    data_array_list = []
    P_val_list = []
    for filename in filenames:
        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=False)

        P_val = float(data_array.attrs['P'])

        P_val_list.append(P_val)

        # Did we calculate slopes?
        try:
            parameters = data_array.attrs
            # Round parameters to correct number of significant figures
            parameters = {k: round(v,3) if
                    isinstance(v,float) else v for k,v in
                    parameters.items()}
            # Ensure zeros are ints, not floats
            parameters = {k: 0 if v == 0 else v for k,v in
                    parameters.items()}

            slope_filename = data_csv.find_filenames(load_prefix,
                    'Slope-Statistics', parameters=parameters)
        except:
            pass
        else:
            # There was a slope filenames

            # Extract data
            slope_array = data_csv.load_data(slope_filename,
                    stack_coords=False)

            data_array['d(eta)/dx'] = np.maximum(
                    np.fabs(slope_array['max(eta)/h']),
                    np.fabs(slope_array['min(eta)/h']))

        data_array_list.append(data_array)

    # Arrange data and parameters into 1d array for plotting
    data_arrays = np.empty((1),dtype=object)
    data_arrays[0] = xr.concat(data_array_list, dim=xr.DataArray(P_val_list,
        name='P', dims='P'))
    # Transpose to put P coordinate at end; this makes plotting easier
    data_arrays[0] = data_arrays[0].transpose()
    # Remove P parameter attribute
    data_arrays[0].attrs.pop('P', None)

    fig = plot_shape_statistics_vs_time_template(data_arrays,
            ax_title=None, plot_peak_speed=False,
            plot_max_height=False, plot_max_relative_height=False,
            plot_max_slope=False, plot_peak_time=False,
            plot_peak_speed_integrated=False, plot_inflection_points=False,
            plot_fwhm=False)

#    # Make right axis show t=10
#    for ax in fig.axes:
#        ax.set_xlim(right=10)

    texplot.savefig(fig,save_prefix+'Skew-Asymm-Bulk')

def plot_shape_statistics_solitary_bulk_peak_location(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Shape-Statistic-Peak-Locations'

    # Remove 'P' parameter
    kwargs.pop('P', None)

    filenames = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type' : 'solitary', **kwargs},
            allow_multiple_files=True)

    data_array_list = []
    P_val_list = []
    for filename in filenames:
        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=False)

        P_val = float(data_array.attrs['P'])

        P_val_list.append(P_val)

        # Did we calculate slopes?
        try:
            parameters = data_array.attrs
            # Round parameters to correct number of significant figures
            parameters = {k: round(v,3) if
                    isinstance(v,float) else v for k,v in
                    parameters.items()}
            # Ensure zeros are ints, not floats
            parameters = {k: 0 if v == 0 else v for k,v in
                    parameters.items()}

            slope_filename = data_csv.find_filenames(load_prefix,
                    'Slope-Statistic-Peak-Locations', parameters=parameters)
        except:
            pass
        else:
            # There was a slope filenames

            # Extract data
            slope_array = data_csv.load_data(slope_filename,
                    stack_coords=False)

            data_array['d(eta)/dx'] = np.maximum(
                    np.fabs(slope_array['max(eta)/h']),
                    np.fabs(slope_array['min(eta)/h']))

        data_array_list.append(data_array)

    # Arrange data and parameters into 1d array for plotting
    data_arrays = np.empty((1),dtype=object)
    data_arrays[0] = xr.concat(data_array_list, dim=xr.DataArray(P_val_list,
        name='P', dims='P'))
    # Transpose to put P coordinate at end; this makes plotting easier
    data_arrays[0] = data_arrays[0].transpose()
    # Remove P parameter attribute
    data_arrays[0].attrs.pop('P', None)

    ax_xlabel = r'Peak Location $x_{{\text{{peak}}}}/h_0$'

    x_coordinate = 'x_peak/h'

    for iy in range(data_arrays.shape[0]):
        # Interpolate data
        data_arrays[iy] = data_arrays[iy].interpolate_na(
                'x_peak/h', method='linear')
        # Trim data
        data_arrays[iy] = data_arrays[iy].where(
                np.logical_and(data_arrays[iy]['x_peak/h']>=-5,
                data_arrays[iy]['x_peak/h']<=40), drop=True)

    fig = plot_shape_statistics_vs_time_template(data_arrays,
            x_coordinate=x_coordinate, ax_title=None,
            ax_xlabel=ax_xlabel, plot_peak_speed=False,
            plot_max_height=False, plot_max_relative_height=False,
            plot_max_slope=False, plot_peak_time=False,
            plot_peak_speed_integrated=False,
            plot_inflection_points=False, plot_fwhm=False,
            plot_relative_fwhm=False, plot_fwhm_spatial=False)

    texplot.savefig(fig,save_prefix+'Skew-Asymm-Bulk-Peak-Location')

def plot_shape_statistics_solitary_falk(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Shape-Statistics'

    # Remove 'P' parameter
    kwargs.pop('P', None)

    # Set the slope
    slope = 0.01

    filenames = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type' : 'solitary', **kwargs,
                'slope' : slope},
            allow_multiple_files=True)

    data_array_list = []
    P_val_list = []
    for filename in filenames:
        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=False)

        P_val = float(data_array.attrs['P'])

        P_val_list.append(P_val)

        # Did we calculate slopes?
        try:
            parameters = data_array.attrs
            # Round parameters to correct number of significant figures
            parameters = {k: round(v,3) if
                    isinstance(v,float) else v for k,v in
                    parameters.items()}
            # Ensure zeros are ints, not floats
            parameters = {k: 0 if v == 0 else v for k,v in
                    parameters.items()}

            slope_filename = data_csv.find_filenames(load_prefix,
                    'Slope-Statistics', parameters=parameters)
        except:
            pass
        else:
            # There was a slope filenames

            # Extract data
            slope_array = data_csv.load_data(slope_filename,
                    stack_coords=False)

            data_array['d(eta)/dx'] = np.maximum(
                    np.fabs(slope_array['max(eta)/h']),
                    np.fabs(slope_array['min(eta)/h']))

        data_array_list.append(data_array)

    # Arrange data and parameters into 1d array for plotting
    data_arrays = np.empty((1),dtype=object)
    data_arrays[0] = xr.concat(data_array_list, dim=xr.DataArray(P_val_list,
        name='P', dims='P'))
    # Transpose to put P coordinate at end; this makes plotting easier
    data_arrays[0] = data_arrays[0].transpose()
    # Remove P parameter attribute
    data_arrays[0].attrs.pop('P', None)

    label_padding_horz = 0.3

    fig = plot_shape_statistics_vs_time_template(data_arrays,
            ax_title=None, plot_max_height=False,
            plot_inflection_points=False, plot_peak_time=False,
            plot_peak_speed=False, plot_fwhm=False,
            plot_relative_fwhm=False, plot_skewness=False,
            plot_asymmetry=False, label_padding_horz=label_padding_horz,
            legend_loc='lower right',
            bbox_to_anchor_legend=(1.0,0.15),
            )

    ax = atleast_2d(fig.axes)
    for ix in range(ax.shape[1]):
        ax[0,ix].set_ylim(bottom=0)
        ax[1,ix].set_ylim(bottom=0)
        ax[-1,ix].set_ylim(top=0)

    fig.subplots_adjust(left=0.2,right=0.8)

    texplot.savefig(fig,save_prefix+'Skew-Asymm-Falk')

def plot_shape_statistics_flat_bottom_forced_validation(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Flat-Bottom-Forced-Shape-Statistics'

    # Remove 'P' parameter
    kwargs.pop('P', None)

    slope = 0

    filenames = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type' : 'solitary', **kwargs, 'slope' : slope},
            allow_multiple_files=True)

    data_array_list = []
    P_val_list = []
    for filename in filenames:
        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=False)

        P_val = float(data_array.attrs['P'])

        P_val_list.append(P_val)

        # Did we calculate slopes?
        try:
            parameters = data_array.attrs
            # Round parameters to correct number of significant figures
            parameters = {k: round(v,3) if
                    isinstance(v,float) else v for k,v in
                    parameters.items()}
            # Ensure zeros are ints, not floats
            parameters = {k: 0 if v == 0 else v for k,v in
                    parameters.items()}

            slope_filename = data_csv.find_filenames(load_prefix,
                    'Slope-Statistics', parameters=parameters)
        except:
            pass
        else:
            # There was a slope filenames

            # Extract data
            slope_array = data_csv.load_data(slope_filename,
                    stack_coords=False)

            data_array['d(eta)/dx'] = np.maximum(
                    np.fabs(slope_array['max(eta)/h']),
                    np.fabs(slope_array['min(eta)/h']))

        data_array_list.append(data_array)

    # Arrange data and parameters into 1d array for plotting
    data_arrays = np.empty((1),dtype=object)
    data_arrays[0] = xr.concat(data_array_list, dim=xr.DataArray(P_val_list,
        name='P', dims='P'))
    # Transpose to put P coordinate at end; this makes plotting easier
    data_arrays[0] = data_arrays[0].transpose()
    # Remove P parameter attribute
    data_arrays[0].attrs.pop('P', None)

    fig = plot_shape_statistics_template(data_arrays,
            ax_title=None, plot_peak_speed=False,
            plot_bathymetry=False, show_legend=True,
            x_coordinate='t*sqrt(g/h)')

#    # Make right axis show t=10
#    for ax in fig.axes:
#        ax.set_xlim(right=10)

    texplot.savefig(fig,save_prefix+'Skew-Asymm-Flat-Bottom-Forced-Validation')

def plot_shape_statistics_cnoidal(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Shape-Statistics'

    # Remove 'P' parameter
    kwargs.pop('P', None)

    # Arrange data and parameters into 1d array for plotting
    data_arrays = np.empty((2),dtype=object)

    mu = float(kwargs.get('mu'))

    for indx_num, mu_val in enumerate(round_sig_figs([mu,7/8*mu])):
        filenames = data_csv.find_filenames(load_prefix, filename_base,
                parameters={'wave_type' : 'cnoidal', **kwargs,
                    'mu' : mu_val},
                allow_multiple_files=True)

        data_array_list = []
        P_val_list = []
        for filename in filenames:
            # Extract data
            data_array = data_csv.load_data(filename, stack_coords=False)

            P_val = float(data_array.attrs['P'])

            P_val_list.append(P_val)

            # Did we calculate slopes?
            try:
                parameters = data_array.attrs
                # Round parameters to correct number of significant figures
                parameters = {k: round(v,3) if
                        isinstance(v,float) else v for k,v in
                        parameters.items()}
                # Ensure zeros are ints, not floats
                parameters = {k: 0 if v == 0 else v for k,v in
                        parameters.items()}

                slope_filename = data_csv.find_filenames(load_prefix,
                        'Slope-Statistics', parameters=parameters)
            except:
                pass
            else:
                # There was a slope filenames

                # Extract data
                slope_array = data_csv.load_data(slope_filename,
                        stack_coords=False)

                data_array['d(eta)/dx'] = np.maximum(
                        np.fabs(slope_array['max(eta)/h']),
                        np.fabs(slope_array['min(eta)/h']))

                data_array_list.append(data_array)

        data_arrays[indx_num] = xr.concat(data_array_list,
                dim=xr.DataArray(P_val_list, name='P', dims='P'))
        # Transpose to put P coordinate at end; this makes plotting easier
        data_arrays[indx_num] = data_arrays[indx_num].transpose()
        # Remove P parameter attribute
        data_arrays[indx_num].attrs.pop('P', None)

    fig = plot_shape_statistics_vs_time_template(data_arrays)

    texplot.savefig(fig,save_prefix+'Skew-Asymm-Cnoidal')

def plot_shape_statistics_cnoidal_GM(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Shape-Statistics'

    kwargs['forcing_type'] = 'GM'

    # Remove 'P' parameter
    kwargs.pop('P', None)

    # Arrange data and parameters into 1d array for plotting
    data_arrays = np.empty((2),dtype=object)

    mu = float(kwargs.get('mu'))

    for indx_num, mu_val in enumerate(round_sig_figs([mu,7/8*mu])):
        filenames = data_csv.find_filenames(load_prefix, filename_base,
                parameters={'wave_type' : 'cnoidal', **kwargs,
                    'mu' : mu_val},
                allow_multiple_files=True)

        data_array_list = []
        P_val_list = []
        for filename in filenames:
            # Extract data
            data_array = data_csv.load_data(filename, stack_coords=False)

            P_val = float(data_array.attrs['P'])

            P_val_list.append(P_val)

            # Did we calculate slopes?
            try:
                parameters = data_array.attrs
                # Round parameters to correct number of significant figures
                parameters = {k: round(v,3) if
                        isinstance(v,float) else v for k,v in
                        parameters.items()}
                # Ensure zeros are ints, not floats
                parameters = {k: 0 if v == 0 else v for k,v in
                        parameters.items()}

                slope_filename = data_csv.find_filenames(load_prefix,
                        'Slope-Statistics', parameters=parameters)
            except:
                pass
            else:
                # There was a slope filenames

                # Extract data
                slope_array = data_csv.load_data(slope_filename,
                        stack_coords=False)

                data_array['d(eta)/dx'] = np.maximum(
                        np.fabs(slope_array['max(eta)/h']),
                        np.fabs(slope_array['min(eta)/h']))

            data_array_list.append(data_array)

        data_arrays[indx_num] = xr.concat(data_array_list,
                dim=xr.DataArray(P_val_list, name='P', dims='P'))
        # Transpose to put P coordinate at end; this makes plotting easier
        data_arrays[indx_num] = data_arrays[indx_num].transpose()
        # Remove P parameter attribute
        data_arrays[indx_num].attrs.pop('P', None)

    fig = plot_shape_statistics_vs_time_template(data_arrays)

    texplot.savefig(fig,save_prefix+'Skew-Asymm-Cnoidal-GM')

def plot_shape_statistics_vs_depth(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Shape-vs-Depth'

    # Remove 'mu' parameter
    kwargs.pop('mu', None)

    filename = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type' : 'cnoidal', **kwargs})

    # Extract data
    data_array = data_csv.load_data(filename, stack_coords=False)

    # Arrange data and parameters into 1d array for plotting
    data_arrays = np.empty((1),dtype=object)
    data_arrays[0] = data_array

    fig = plot_shape_statistics_vs_depth_template(data_arrays)

    texplot.savefig(fig,save_prefix+'Skew-Asymm-Cnoidal-kh')

def plot_shape_statistics_vs_press_solitary(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Shape-vs-Press'

    # Remove 'mu' parameter
    kwargs.pop('P', None)

    filename = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type' : 'solitary', **kwargs})

    # Extract data
    data_array = data_csv.load_data(filename, stack_coords=False)

    # Arrange data and parameters into 1d array for plotting
    data_arrays = np.empty((1),dtype=object)
    data_arrays[0] = data_array

    fig = plot_shape_statistics_vs_depth_template(data_arrays,
            x_coordinate = 'P',
            ax_xlabel = r'Pressure $P k/(\rho_w g \epsilon_0)$')

    texplot.savefig(fig,save_prefix+'Skew-Asymm-P')

def plot_shape_statistics_vs_press_cnoidal(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Shape-vs-Press'

    # Remove 'mu' parameter
    kwargs.pop('P', None)

    filename = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type' : 'cnoidal', **kwargs})

    # Extract data
    data_array = data_csv.load_data(filename, stack_coords=False)

    # Arrange data and parameters into 1d array for plotting
    data_arrays = np.empty((1),dtype=object)
    data_arrays[0] = data_array

    fig = plot_shape_statistics_vs_depth_template(data_arrays,
            x_coordinate = 'P',
            ax_xlabel = r'Pressure $P k/(\rho_w g \epsilon_0)$')

    texplot.savefig(fig,save_prefix+'Skew-Asymm-Cnoidal-P')

def plot_energy(load_prefix, save_prefix, fit_energy=False, *args, **kwargs):
    filename_base = 'Shape-Statistics'

    # Remove 'P' parameter
    kwargs.pop('P', None)

    filenames = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type' : 'cnoidal', **kwargs},
            allow_multiple_files=True)

    data_array_list = []
    P_val_list = []
    for filename in filenames:
        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=False)

        P_val = float(data_array.attrs['P'])

        P_val_list.append(P_val)
        data_array_list.append(data_array)

    # Arrange data and parameters into 1d array for plotting
    data_arrays = np.empty((1),dtype=object)
    data_arrays[0] = xr.concat(data_array_list, dim=xr.DataArray(P_val_list,
        name='P', dims='P'))
    # Transpose to put P coordinate at end; this makes plotting easier
    data_arrays[0] = data_arrays[0].transpose()
    # Remove P parameter attribute
    data_arrays[0].attrs.pop('P', None)

    fig = plot_energy_template(data_arrays)

    if fit_energy:
        # Interpolate data
        for iy in range(data_arrays.shape[0]):
            data_arrays[iy] = data_arrays[iy].interpolate_na(
                    't*sqrt(g/h)', method='spline')

        # Plot best fit exponential
        ax = fig.axes[0]
        t = data_arrays[0]['x/h']
        Ps = data_arrays[0]['P']
        # Get E
        energy = data_arrays[0]['E/E_0']
        # Fit with exponential
        fit = np.empty(Ps.size)
        variance = np.empty(Ps.size)
        for elem,_ in enumerate(Ps):
            if Ps[elem] == 0.0:
                # Can't calculate covariance for unforced case
                fit[elem] = np.nan
                variance[elem] = np.nan
                continue
            result = curve_fit(lambda t,b:
                    np.exp(b*Ps[elem]*t), t, energy[:,elem], p0=(1/2))
            fit[elem] = result[0][0] # store slope
            variance[elem] = result[1][0,0] # store slope variance
        print('Mean exponential factor (Jeffreys, cnoidal): '+str(np.nanmean(fit)))
        print('Maximum STD of exponential factor: '+str(np.sqrt(np.nanmax(variance))))
        # Calculate energy using best fit
        energy_fit = np.exp(np.outer(t,Ps*fit))
        # Plot
        ax.plot(t, energy_fit, color='y', zorder=-1)

    texplot.savefig(fig,save_prefix+'Total-Energy-Jeffreys')

def plot_energy_solitary(load_prefix, save_prefix, fit_energy=False, *args, **kwargs):
    filename_base = 'Shape-Statistics'

    # Remove 'P' parameter
    kwargs.pop('P', None)

    filenames = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type' : 'solitary', **kwargs},
            allow_multiple_files=True)

    data_array_list = []
    P_val_list = []
    for filename in filenames:
        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=False)

        P_val = float(data_array.attrs['P'])

        P_val_list.append(P_val)
        data_array_list.append(data_array)

    # Arrange data and parameters into 1d array for plotting
    data_arrays = np.empty((1),dtype=object)
    data_arrays[0] = xr.concat(data_array_list, dim=xr.DataArray(P_val_list,
        name='P', dims='P'))
    # Transpose to put P coordinate at end; this makes plotting easier
    data_arrays[0] = data_arrays[0].transpose()
    # Remove P parameter attribute
    data_arrays[0].attrs.pop('P', None)

    fig = plot_energy_template(data_arrays)

    if fit_energy:
        # Interpolate data
        for iy in range(data_arrays.shape[0]):
            data_arrays[iy] = data_arrays[iy].interpolate_na(
                    'x/h', method='spline')

        # Plot best fit exponential
        ax = fig.axes[0]
        t = data_arrays[0]['x/h']
        Ps = data_arrays[0]['P']
        # Get E
        energy = data_arrays[0]['E/E_0']
        # Fit with exponential
        fit = np.empty(Ps.size)
        variance = np.empty(Ps.size)
        for elem,_ in enumerate(Ps):
            if Ps[elem] == 0.0:
                # Can't calculate covariance for unforced case
                fit[elem] = np.nan
                variance[elem] = np.nan
                continue
            result = curve_fit(lambda t,b:
                    1/(1-b*Ps[elem]*t)**2, t, energy[:,elem], p0=(1/5))
            fit[elem] = result[0][0] # store slope
            variance[elem] = result[1][0,0] # store slope variance
        print('Mean b factor (Jeffreys, solitary): '+str(np.nanmean(fit)))
        print('Maximum STD of exponential factor: '+str(np.sqrt(np.nanmax(variance))))
        # Calculate energy using best fit
        energy_fit = 1/(1-np.outer(t,Ps*fit))**2
        # Plot
        ax.plot(t, energy_fit, color='y', zorder=-1)

    texplot.savefig(fig,save_prefix+'Total-Energy-Jeffreys-Solitary')

def plot_energy_GM(load_prefix, save_prefix, fit_energy=False, *args, **kwargs):
    filename_base = 'Shape-Statistics'

    # Remove 'P' parameter
    kwargs.pop('P', None)

    kwargs['forcing_type'] = 'GM'

    filenames = data_csv.find_filenames(load_prefix, filename_base,
            parameters={'wave_type' : 'cnoidal', **kwargs},
            allow_multiple_files=True)

    data_array_list = []
    P_val_list = []
    for filename in filenames:
        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=False)

        P_val = float(data_array.attrs['P'])

        P_val_list.append(P_val)
        data_array_list.append(data_array)

    # Arrange data and parameters into 1d array for plotting
    data_arrays = np.empty((1),dtype=object)
    data_arrays[0] = xr.concat(data_array_list, dim=xr.DataArray(P_val_list,
        name='P', dims='P'))
    # Transpose to put P coordinate at end; this makes plotting easier
    data_arrays[0] = data_arrays[0].transpose()
    # Remove P parameter attribute
    data_arrays[0].attrs.pop('P', None)

    fig = plot_energy_template(data_arrays)

    if fit_energy:
        # Interpolate data
        for iy in range(data_arrays.shape[0]):
            data_arrays[iy] = data_arrays[iy].interpolate_na(
                    'x/h', method='spline')

        # Plot best fit exponential
        ax = fig.axes[0]
        t = data_arrays[0]['x/h']
        Ps = data_arrays[0]['P']
        # Get E
        energy = data_arrays[0]['E/E_0']
        # Fit with exponential
        from scipy.optimize import curve_fit
        fit = np.empty(Ps.size)
        variance = np.empty(Ps.size)
        for elem,_ in enumerate(Ps):
            if Ps[elem] == 0.0:
                # Can't calculate covariance for unforced case
                fit[elem] = np.nan
                variance[elem] = np.nan
                continue
            result = curve_fit(lambda t,b:
                    np.exp(b*Ps[elem]*t), t, energy[:,elem], p0=(1/2))
            fit[elem] = result[0][0] # store slope
            variance[elem] = result[1][0,0] # store slope variance
        print('Mean exponential factor (GM, cnoidal): '+str(np.nanmean(fit)))
        print('Maximum STD of exponential factor: '+str(np.sqrt(np.nanmax(variance))))
        energy_fit = np.exp(np.outer(t,Ps*fit))
        # Plot
        ax.plot(t, energy_fit, color='y', zorder=-1)

    texplot.savefig(fig,save_prefix+'Total-Energy-GM')

def plot_power_spec_vs_kappa(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Power-Spec-vs-Kappa'

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((2,1),dtype=object)

    P = float(kwargs.get('P'))

    for indx_num, P_val in enumerate([P,-P]):
        filename = data_csv.find_filenames(load_prefix, filename_base,
                parameters={'wave_type' : 'cnoidal', **kwargs,
                    'P' : P_val})

        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        indx = np.unravel_index(indx_num,data_arrays.shape)
        data_arrays[indx] = data_array

    fig = plot_power_spec_vs_kappa_template(data_arrays)

    texplot.savefig(fig,save_prefix+'Power-Spectrum-Jeffreys')

def plot_power_spec_vs_kappa_GM(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Power-Spec-vs-Kappa'

    kwargs['forcing_type'] = 'GM'

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((2,1),dtype=object)

    P = float(kwargs.get('P'))

    for indx_num, P_val  in enumerate([P,-P]):
        filename = data_csv.find_filenames(load_prefix, filename_base,
                parameters={'wave_type' : 'cnoidal', **kwargs,
                    'P' : P_val})

        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        indx = np.unravel_index(indx_num,data_arrays.shape)
        data_arrays[indx] = data_array

    fig = plot_power_spec_vs_kappa_template(data_arrays)

    texplot.savefig(fig,save_prefix+'Power-Spectrum-GM')

def plot_power_spec_vs_time(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Power-Spec-vs-Time'

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((2,1),dtype=object)

    P = float(kwargs.get('P'))

    for indx_num, P_val in enumerate([P,-P]):
        filename = data_csv.find_filenames(load_prefix, filename_base,
                parameters={'wave_type' : 'cnoidal', **kwargs,
                    'P' : P_val})

        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        indx = np.unravel_index(indx_num,data_arrays.shape)
        data_arrays[indx] = data_array

    fig = plot_power_spec_vs_time_template(data_arrays)

    texplot.savefig(fig,save_prefix+'Power-Spectrum-vs-Time-Jeffreys')

def plot_power_spec_vs_time_GM(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Power-Spec-vs-Time'

    kwargs['forcing_type'] = 'GM'

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((2,1),dtype=object)

    P = float(kwargs.get('P'))

    for indx_num, P_val in enumerate([P,-P]):
        filename = data_csv.find_filenames(load_prefix, filename_base,
                parameters={'wave_type' : 'cnoidal', **kwargs,
                    'P' : P_val})

        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        indx = np.unravel_index(indx_num,data_arrays.shape)
        data_arrays[indx] = data_array

    fig = plot_power_spec_vs_time_template(data_arrays)

    texplot.savefig(fig,save_prefix+'Power-Spectrum-vs-Time-GM')

def plot_wavenum_freq(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Wavenum-Freq'

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((2,1),dtype=object)

    P = float(kwargs.get('P'))

    for indx_num, P_val in enumerate([P,-P]):
        filename = data_csv.find_filenames(load_prefix, filename_base,
                parameters={'wave_type' : 'cnoidal', **kwargs,
                    'P' : P_val})

        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        indx = np.unravel_index(indx_num,data_arrays.shape)
        data_arrays[indx] = data_array

    fig = plot_wavenum_freq_template(data_arrays)

    texplot.savefig(fig,save_prefix+'Double-Power-Spectrum-Jeffreys')

def plot_wavenum_freq_GM(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Wavenum-Freq'

    kwargs['forcing_type'] = 'GM'

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((2,1),dtype=object)

    P = float(kwargs.get('P'))

    for indx_num, P_val in enumerate([P,-P]):
        filename = data_csv.find_filenames(load_prefix, filename_base,
                parameters={'wave_type' : 'cnoidal', **kwargs,
                    'P' : P_val})

        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        indx = np.unravel_index(indx_num,data_arrays.shape)
        data_arrays[indx] = data_array

    fig = plot_wavenum_freq_template(data_arrays)

    texplot.savefig(fig,save_prefix+'Double-Power-Spectrum-GM')

def plot_xt_offset_solitary(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'XT-Offset'

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((2,1),dtype=object)

    P = float(kwargs.get('P'))

    for indx_num, P_val in enumerate([P,-P]):
        filename = data_csv.find_filenames(load_prefix, filename_base,
                parameters={'wave_type' : 'solitary', **kwargs,
                    'P' : P_val})

        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        indx = np.unravel_index(indx_num,data_arrays.shape)
        data_arrays[indx] = data_array

    fig = plot_xt_offset_template(data_arrays)

    texplot.savefig(fig,save_prefix+'XT-Offset')

def plot_xt_offset_cnoidal(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'XT-Offset'

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((2,1),dtype=object)

    P = float(kwargs.get('P'))

    for indx_num, P_val in enumerate([P,-P]):
        filename = data_csv.find_filenames(load_prefix, filename_base,
                parameters={'wave_type' : 'cnoidal', **kwargs,
                    'P' : P_val})

        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        indx = np.unravel_index(indx_num,data_arrays.shape)
        data_arrays[indx] = data_array

    fig = plot_xt_offset_template(data_arrays)

    texplot.savefig(fig,save_prefix+'XT-Offset-Cnoidal')

def plot_biviscosity(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Biviscosity'

    # Remove 'nu_bi' parameter
    kwargs.pop('nu_bi', None)

    # Remove 'P' parameter
    kwargs.pop('P', None)

    # Arrange data and parameters into 1d array for plotting
    data_arrays = np.empty((1),dtype=object)

    mu = float(kwargs.get('mu'))

    for indx_num, mu_val in enumerate([mu]):
        filenames = data_csv.find_filenames(load_prefix, filename_base,
                parameters={'wave_type' : 'cnoidal', **kwargs,
                    'mu' : mu_val},
                allow_multiple_files=True)

        data_array_list = []
        nu_bi_val_list = []
        for filename in filenames:
            # Extract data
            data_array = data_csv.load_data(filename, stack_coords=False)

            nu_bi_val = float(data_array.attrs['nu_bi'])

            nu_bi_val_list.append(nu_bi_val)
            data_array_list.append(data_array)

        data_arrays[indx_num] = xr.concat(data_array_list,
                dim=xr.DataArray(nu_bi_val_list, name='nu_bi', dims='nu_bi'))
        # Transpose to put P coordinate at end; this makes plotting easier
        data_arrays[indx_num] = data_arrays[indx_num].transpose()
        # Remove P parameter attribute
        data_arrays[indx_num].attrs.pop('nu_bi', None)

    fig = plot_shape_statistics_vs_time_template(data_arrays,
            color_class='sequential', legend_sig_figs=3,
            legend_title=r'Biviscosity'+'\n'+\
                    r'$\nu L_0/(\rho_w g \epsilon_0)$',
            ax_title=r'$\epsilon_0 = {eps}$, $\mu = {mu}$, '+\
                    r'$P /(\rho_w g L_0 \epsilon_0)= 0$')

    texplot.savefig(fig,save_prefix+'Biviscosity')

def plot_decaying_no_nu_bi(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Decaying-no-NuBi'

    # Remove 'P' parameter
    kwargs.pop('P', None)

    # Arrange data and parameters into 1d array for plotting
    data_arrays = np.empty((2),dtype=object)

    mu = float(kwargs.get('mu'))

    for indx_num, mu_val in enumerate(round_sig_figs([mu,7/8*mu])):
        filenames = data_csv.find_filenames(load_prefix, filename_base,
                parameters={'wave_type' : 'cnoidal', **kwargs,
                    'mu' : mu_val},
                allow_multiple_files=True)

        data_array_list = []
        P_val_list = []
        for filename in filenames:
            # Extract data
            data_array = data_csv.load_data(filename, stack_coords=False)

            P_val = float(data_array.attrs['P'])

            P_val_list.append(P_val)
            data_array_list.append(data_array)

        data_arrays[indx_num] = xr.concat(data_array_list,
                dim=xr.DataArray(P_val_list, name='P', dims='P'))
        # Transpose to put P coordinate at end; this makes plotting easier
        data_arrays[indx_num] = data_arrays[indx_num].transpose()
        # Remove P parameter attribute
        data_arrays[indx_num].attrs.pop('P', None)

    fig = plot_shape_statistics_vs_time_template(data_arrays,
            color_class='inverse_sequential')

    texplot.savefig(fig,save_prefix+'Decaying-no-NuBi')

def plot_spacetime_mesh(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Full-Snapshots'

    # Using the default list of parameters, generate plots for ones with
    # slightly different parameters
    parameter_list = [
#            {**kwargs, 'label':''},
#            {**kwargs, 'forcing_type':'GM', 'label':'GM'},
            {**kwargs, 'wave_type':'solitary', 'label':'solitary'},
            {**kwargs, 'wave_type':'solitary', 'P':-kwargs.get('P',0),
                'label':'solitary_neg'},
#            {**kwargs, 'P':-kwargs.get('P',0), 'label':'neg'},
#            {**kwargs, 'mu':round_sig_figs(7/8*kwargs.get('mu',0)), 'label':'double_mu'},
            ]
    for parameters in parameter_list:

        filename = data_csv.find_filenames(load_prefix, filename_base,
                parameters=parameters)

        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=True)

        # Arrange data and parameters into 2d array for plotting
        data_arrays = np.empty((1,1),dtype=object)
        data_arrays[0,0] = data_array

        norm_by_wavelength = data_array.attrs['wave_type'] == 'cnoidal'

        fig = plot_spacetime_mesh_template(data_arrays,
                norm_by_wavelength=norm_by_wavelength)

        texplot.savefig(fig,save_prefix+'Spacetime-Mesh'+\
                ('_'+parameters['label'] if parameters['label'] != ''
                    else ''))

def plot_metrics(load_prefix, save_prefix, *args, **kwargs):
    filename_base = 'Metrics'

    # Using the default list of parameters, generate plots for ones with
    # slightly different parameters
    parameter_list = [
            {**kwargs, 'wave_type':'solitary', 'label':'solitary'},
            ]
    for parameters in parameter_list:

        filename = data_csv.find_filenames(load_prefix, filename_base,
                parameters=parameters)

        # Extract data
        data_array = data_csv.load_data(filename, stack_coords=False,
                coord_names=['xStep','tStep','nu_bi'])

        data_array = data_array[{'nu_bi':0}]

        # Arrange data and parameters into 2d array for plotting
        data_arrays = np.empty((1,2),dtype=object)

        data_arrays[0,0] = data_array['Stopping time']
        data_arrays[0,1] = data_array['Normalized RMS change']

        data_arrays[0,0].attrs = data_array.attrs
        data_arrays[0,1].attrs = data_array.attrs

        norm_by_wavelength = data_array.attrs['wave_type'] == 'cnoidal'

        ax_title = np.array([['Stopping time',
            'Normalized RMS change']])

        fig = plot_metrics_mesh_template(data_arrays,
                norm_by_wavelength=norm_by_wavelength, suptitle='',
                ax_title=ax_title)

        texplot.savefig(fig,save_prefix+'Metrics'+\
                ('_'+parameters['label'] if parameters['label'] != ''
                    else ''))

def plot_forcing_types(load_prefix, save_prefix, *args, **kwargs):

    import scipy.special as spec
    from scipy.fftpack import diff as psdiff
    height = 2
    P = 1

    WaveLength = 2*np.pi
    kwargs['WaveLength'] = WaveLength
    numWaves = 1
    xLen_forcing = WaveLength*numWaves
    dx_forcing = 0.01
    x = np.arange(0,xLen_forcing,dx_forcing)

    m = 0.1

    K = spec.ellipk(m)
    E = spec.ellipe(m)

    cn = spec.ellipj(x/WaveLength*2*K,m)[1]
    trough = height/m*(1-m-E/K)
    y0 = trough + height*cn**2

    # Convert eta' = eta/a = eta/h*eps to eta'/2 = eta/(2*a) = eta/H
    Profile = 1/2*y0
    Jeffreys = P*psdiff(Profile, period=xLen_forcing)
    GM = P*np.roll(Profile,
            shift=int(round(-float(kwargs.get('psi_P'))*WaveLength/(2*np.pi)/dx_forcing)),
            axis=0)

    # Arrange data and parameters into 2d array for plotting
    data_arrays = np.empty((3,1),dtype=object)

    for indx_num, plot in enumerate([Profile, Jeffreys, GM]):
        indx = np.unravel_index(indx_num,data_arrays.shape)
        data_arrays[indx] = xr.DataArray(plot,
                dims=['x/lambda'],
                coords=[x])
        data_arrays[indx].attrs = kwargs

    fig = plot_forcing_types_template(data_arrays)

    texplot.savefig(fig,save_prefix+'Forcing-Types')

def main():
    load_prefix = '../Data/Processed/'
    save_prefix = '../Reports/Figures/'

    # Remove default margins
    mpl.rcParams['axes.xmargin'] = 0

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
            'trig_verf_no_nu_bi' : plot_trig_verf_no_nu_bi,
            'trig_statistics_no_nu_bi' : plot_trig_statistics_no_nu_bi,
#            'long_verf_solitary_no_nu_bi' : plot_long_verf_solitary_no_nu_bi,
#            'long_verf_cnoidal_no_nu_bi' : plot_long_verf_cnoidal_no_nu_bi,
#            'long_statistics_solitary_no_nu_bi' : plot_long_statistics_solitary_no_nu_bi,
#            'long_statistics_cnoidal_no_nu_bi' : plot_long_statistics_cnoidal_no_nu_bi,
            'trig_verf' : plot_trig_verf,
            'trig_statistics' : plot_trig_statistics,
#            'long_verf_solitary' : plot_long_verf_solitary,
#            'long_verf_cnoidal' : plot_long_verf_cnoidal,
#            'long_statistics_solitary' : plot_long_statistics_solitary,
#            'long_statistics_cnoidal' : plot_long_statistics_cnoidal,
            'verf_solitary' : plot_verf_solitary,
            'knowles_validation' : plot_knowles_validation,
            'knowles_findiff_validation' : plot_knowles_findiff_validation,
            'flat_bottom_comoving_validation' : plot_flat_bottom_comoving_validation,
            'flat_bottom_knowles_validation' : plot_flat_bottom_knowles_validation,
            'flat_bottom_forced_validation' : plot_flat_bottom_forced_validation,
            'flat_bottom_boundary_validation' : plot_flat_bottom_boundary_validation,
            'greens_law_validation' : plot_greens_law_validation,
            'shoaling_rate_validation' : plot_shoaling_rate_validation,
            'pos_solitary' : plot_pos_solitary,
            'neg_solitary' : plot_neg_solitary,
            'pos_neg_solitary' : plot_pos_neg_solitary,
            'pos_neg_solitary_production' : plot_pos_neg_solitary_production,
            'pos_neg_solitary_falk' : plot_pos_neg_solitary_falk,
            'pos_neg_solitary_slope_velocity' : plot_pos_neg_solitary_slope_velocity,
            'locations_solitary_production' : plot_locations_solitary_production,
            'locations_solitary_production_wind' : plot_locations_solitary_production_wind,
#            'pos_neg_solitary_terms' : plot_pos_neg_solitary_terms,
            'print_solitary_unforced_difference': print_solitary_unforced_difference,
            'print_convergence_profile_difference' : print_convergence_profile_difference,
            'print_convergence_breakpoint_difference' : print_convergence_breakpoint_difference,
            'pos_neg_solitary_tail' : plot_pos_neg_solitary_tail,
            'pos_neg_solitary_tail_thumbnail' : plot_pos_neg_solitary_tail_thumbnail,
            'pos_neg_solitary_and_sech' : plot_pos_neg_solitary_and_sech,
            'pos_neg_solitary_and_shelf' : plot_pos_neg_solitary_and_shelf,
#            'pos_cnoidal' : plot_pos_cnoidal,
#            'neg_cnoidal' : plot_neg_cnoidal,
#            'pos_neg_cnoidal' : plot_pos_neg_cnoidal,
#            'pos_neg_cnoidal_GM' : plot_pos_neg_cnoidal_GM,
            'pos_neg_slope_solitary' : plot_pos_neg_slope_solitary,
#            'pos_neg_slope_cnoidal' : plot_pos_neg_slope_cnoidal,
#            'pos_neg_slope_cnoidal_GM' : plot_pos_neg_slope_cnoidal_GM,
            'quality_control' : plot_quality_control,
            'slope_statistics_solitary' : plot_slope_statistics_solitary,
#            'slope_statistics_cnoidal' : plot_slope_statistics_cnoidal,
            'breaking_wave_shape' : plot_breaking_wave_shape,
            'breaking_wave_shape_difference' : plot_breaking_wave_shape_difference,
            'slope_max' : plot_slope_maximums,
            'froude_dependence' : plot_froude_dependence,
            'break_locations' : plot_break_locations,
            'break_locations_U' : plot_break_locations_U,
            'break_locations_falk' : plot_break_locations_falk,
            'break_depths' : plot_break_depths,
            'break_depths_U' : plot_break_depths_U,
            'break_height_to_depths' : plot_break_height_to_depths,
            'break_height_to_depths_U' : plot_break_height_to_depths_U,
            'print_phase_speed_differences' : print_phase_speed_differences,
            'print_time_steps' : print_time_steps,
            'print_domain_widths' : print_domain_widths,
            'print_constant_coefficients' : print_constant_coefficients,
            'shape_statistics_solitary' : plot_shape_statistics_solitary,
            'shape_statistics_solitary_production' : plot_shape_statistics_solitary_production,
            'shape_statistics_solitary_bulk' : plot_shape_statistics_solitary_bulk,
            'shape_statistics_solitary_bulk_peak_location' : plot_shape_statistics_solitary_bulk_peak_location,
            'shape_statistics_solitary_falk' : plot_shape_statistics_solitary_falk,
            'shape_statistics_flat_bottom_forced_validation' : plot_shape_statistics_flat_bottom_forced_validation,
#            'shape_statistics_cnoidal' : plot_shape_statistics_cnoidal,
#            'shape_statistics_cnoidal_GM' : plot_shape_statistics_cnoidal_GM,
#            'shape_statistics_vs_depth' : plot_shape_statistics_vs_depth,
#            'shape_statistics_vs_press_solitary' : plot_shape_statistics_vs_press_solitary,
#            'shape_statistics_vs_press_cnoidal' : plot_shape_statistics_vs_press_cnoidal,
#            'energy' : plot_energy,
            'energy_solitary' : plot_energy_solitary,
#            'energy_GM' : plot_energy_GM,
#            'power_spec_vs_kappa' : plot_power_spec_vs_kappa,
#            'power_spec_vs_kappa_GM' : plot_power_spec_vs_kappa_GM,
#            'power_spec_vs_time' : plot_power_spec_vs_time,
#            'power_spec_vs_time_GM' : plot_power_spec_vs_time_GM,
#            'wavenum_freq' : plot_wavenum_freq,
#            'wavenum_freq_GM' : plot_wavenum_freq_GM,
            'xt_offset_solitary' : plot_xt_offset_solitary,
#            'xt_offset_cnoidal' : plot_xt_offset_cnoidal,
#            'biviscosity' : plot_biviscosity,
#            'spacetime_mesh' : plot_spacetime_mesh,
#            'decaying_no_nu_bi' : plot_decaying_no_nu_bi,
#            'metrics' : plot_metrics,
#            'forcing_types' : plot_forcing_types,
            }

    if len(sys.argv) == 1:
        # No option provided; run all plots
        for function in callable_functions.values():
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
