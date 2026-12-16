'''
Read NASA planetary orbits, download from https://ssd.jpl.nasa.gov/horizons.cgi#top
with format X, Y, Z, VX, VY, VZ format them, and return two data vectors, one 
containing positions and one containing accelerations. 

For the future: Create a class that contains orbits, names and masses. Will
improve appearance.

Written by Pablo Lemos (UCL)
pablo.lemos.18@ucl.ac.uk
Nov 2020
'''

import os
import sys
import pickle
import numpy as np

# Add 'py_sr/' to sys.path BEFORE importing from 'data' or 'simulator'
FINAL_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.realpath(__file__)), ".."))
if FINAL_DIR not in sys.path:
    sys.path.insert(0, FINAL_DIR)

from data.solar_system_names import *
from simulator.base_classes import *


def get_project_data_dir():
    '''Returns the parallel data/ directory next to simulator/'''
    dir_path = os.path.dirname(os.path.realpath(__file__))
    return os.path.abspath(os.path.join(dir_path, "..", "data"))


def read_orbit(name, path):
    ''' Reads the data for a single orbit
    Parameters: 
    -----------
    name: str
        the name of the body
    path: string
        the path to the orbit file

    Returns: 
    --------
    orbit_data : np.array
        a numpy array containing the positions and accelerations for the body 
    '''
    try:
        orbit = np.loadtxt(os.path.join(path, name + '.txt'), usecols=[2, 3, 4, 5, 6, 7],
                           unpack=True, delimiter=',')
    except IndexError:
        orbit = np.genfromtxt(os.path.join(path, name + '.txt'), usecols=[2, 3, 4, 5, 6, 7],
                              unpack=True, delimiter=',',
                              skip_header=22, skip_footer=31
                              )

    return orbit.T


def main(nplanets=0,
         path=None,
         read_data=True):
    ''' Reads the data files and returns a numpy array with the orbits 
    Parameters: 
    -----------
    nplanets: int
        the number of planets to be used. If 0, use all the planets. 
        Defaults to 0
    path: string
        the path to the orbit files. It should contain a folder: 'barycenter'
    read_data: bool
        whether to read data files, or just masses and names, Defauls to true

    Returns: 
    --------
    system : StarSystem
        StarSystem object containing all bodies, masses, positions, and velocities
    '''

    if not path:
        path = get_project_data_dir()

    print('Reading data in Solar System barycenter reference frame from:', path)
    path = os.path.join(path, 'barycenter')

    # If using the default value for nplanets, we use all 8
    if nplanets == 0:
        nplanets = 8

    sun = Body(name='sun', mass=sun_mass)

    if read_data:
        orbit_sun = read_orbit('sun', path)
        sun.add_trajectory(orbit_sun)

    bodies = [sun]

    for i in range(nplanets):
        name = planet_names[i]
        planet = Body(mass=planet_masses[i], name=name)
        if read_data:
            print('Reading data for', name)
            orbit = read_orbit(name, path)
            planet.add_trajectory(orbit)

        bodies.append(planet)

        if name in planets_with_moons:
            j = planets_with_moons.index(name)
            for (name_moon, mass_moon) in zip(moon_names[j], moon_masses[j]):
                moon_file = os.path.join(path, name_moon + '.txt')
                if read_data and not os.path.exists(moon_file):
                    print(f'Skipping {name_moon} (file not found)')
                    continue

                moon = Body(mass=mass_moon, name=name_moon)
                if read_data:
                    print('Reading data for', name_moon)
                    orbit = read_orbit(name_moon, path)
                    moon.add_trajectory(orbit)

                bodies.append(moon)


    return StarSystem(bodies)


if __name__ == "__main__":
    data_dir = get_project_data_dir()
    system = main(nplanets=0, path=data_dir)
    out_path = os.path.join(data_dir, 'solar_system.pkl')
    with open(out_path, 'wb') as file:
        pickle.dump(system, file)
    print(f"Saved {system.numPlanets} bodies to {out_path}")
