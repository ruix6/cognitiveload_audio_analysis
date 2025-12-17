import numpy as np
import eelbrain
from convert_data_to_ndvars import create_sensor

class Booster():
    """ Class to run boosting analysis.

    Methods
    -------
    get_NDVar_from_array(eeg, envelope, sfreq)
        Take feature and EEG data and create Eelbrain NDVar objects.
    boosting(eeg, envelope, tmin, tmax, partition)
        Run boosting analysis using eelbrain.boosting.
    get_results()
        Get the boosting results.

    Usage
    -----
    >>> from boosting_utils import Booster
    >>> booster = Booster(file_list)
    >>> kernels, scores, time_vector = booster.get_results()

    """
    def __init__(
        self,
        file_list: list[str],
        sfreq: int = 128,
        tmin: int = -200e-3,
        tmax: int = 600e-3,
        partition: int = 5,
        length_cut = None
    ) -> None:
        """Initialize the class.

        Parameters
        ----------
        file_list : list[str]
            List of file paths.
        sfreq : int, default=128
            Sampling frequency of the EEG data.
        tmin : float, default=-200e-3
            Start time of the analysis window in seconds.
        tmax : float, default=600e-3
            End time of the analysis window in seconds.
        partition : int, default=5
            Number of partitions for the boosting analysis.
        length_cut : int, default=None
            The length of the data to be cut (s).

        """
        self.file_list = file_list
        self.sensor = create_sensor()
        self.sfreq = sfreq
        self.tmin = tmin
        self.tmax = tmax
        self.partition = partition
        self.length_cut = length_cut
        self.eeg, self.envelope = self.get_NDVar_from_array(self.file_list, self.sfreq, self.sensor, self.length_cut)
        pass

    def get_NDVar_from_array(self, filelist, fs, sensor, length_cut) :
        eeg = []
        envelope = []
        # Time axis
        tstep = 1. / fs

        if length_cut is not None:
            length = int(length_cut * fs)

        for file in filelist:
            data = np.load(file)
            # stimuli = data['envelope'][:,0]
            # response = data['eeg'].T[:stimuli.shape[0],:]
            stimuli = data['envelope'][:,0]
            response = data['eeg'].T
            alpha = (response.shape[0] - stimuli.shape[0]) // 2
            response = response[alpha:stimuli.shape[0]+alpha,:]
            if length_cut is not None:
                mid = response.shape[0] // 2
                stimuli = stimuli[mid-length//2:mid+length//2]
                response = response[mid-length//2:mid+length//2,:]   
            n_times = response.shape[0]
            time = eelbrain.UTS(0, tstep, n_times)
            # Create variables
            temp_env = eelbrain.NDVar(stimuli, (time,), name='envelope')
            temp_eeg = eelbrain.NDVar(response, (time, sensor), name='EEG', info={'unit': 'µV'})

            eeg.append(temp_eeg)
            envelope.append(temp_env)
        
        return eeg, envelope

    def boosting(
        self,
        eeg: list[np.ndarray],
        envelope: list[np.ndarray],
        tmin: float,
        tmax: float,
        partition: int
    ) -> None:
        """ Run boosting analysis using eelbrain.boosting.

        Parameters
        ----------
        eeg : list[ndarray (n_samples, n_channels)]
            EEG data.
        envelope : list[ndarray (n_samples,)]
            Envelope data.
        sfreq : int
            Sampling frequency of the EEG data.
        tmin : float
            Start time of the analysis window.
        tmax : float
            End time of the analysis window.
        partition : int
            Number of partitions for the boosting analysis.

        """
        try:
            kernels, scores, time_vector = [], [], []

            for i in range(len(eeg)):
                boosting_result = eelbrain.boosting(
                    y=eeg[i],
                    x=envelope[i],
                    tstart=tmin,
                    tstop=tmax,
                    scale_data=True,
                    basis=100e-3,
                    partitions=partition,
                    partition_results=False,
                    test=True,
                )

                time_vector.append(boosting_result.h_time.times)
                kernels.append(boosting_result.h)
                scores.append(boosting_result.r.get_data())

            return kernels, scores, time_vector

        except Exception as e:
            raise RuntimeError(f"An error occurred while running boosting analysis: {e}")

    def get_results(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """ Get the boosting results.

        Returns
        -------
        kernels : list[ndarray (1, n_times)]
            Estimated kernels.
        scores : list[ndarray (n_channels,)]
            Boosting scores.
        time_vector : list[ndarray (n_times,)]
            Time course of the estimated kernels.

        """

        kernels, scores, time_vector = self.boosting(
            eeg=self.eeg,
            envelope=self.envelope,
            tmin=self.tmin,
            tmax=self.tmax,
            partition=self.partition
        )

        return kernels, scores, time_vector
