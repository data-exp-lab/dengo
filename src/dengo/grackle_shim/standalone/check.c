/* Smoke test: one cell of warm, partly ionized gas, n_H ~ 1 cm^-3, 1e4 yr. */
#include <math.h>
#include <stdio.h>
#include <grackle.h>

int main(void)
{
    code_units u;
    u.comoving_coordinates = 0;
    u.density_units = 1.67e-24;
    u.length_units = 3.0857e18;
    u.time_units = 3.1557e13;
    u.a_units = 1.0;
    u.a_value = 1.0;
    set_velocity_units(&u);

    chemistry_data chem;
    if (set_default_chemistry_parameters(&chem) == 0) return 1;
    grackle_data->use_grackle = 1;
    grackle_data->with_radiative_cooling = 1;
    grackle_data->primordial_chemistry = 2;
    grackle_verbose = 1;
    if (initialize_chemistry_data(&u) == 0) return 1;

    int dim[3] = {1, 1, 1}, start[3] = {0, 0, 0}, end[3] = {0, 0, 0};
    gr_float rho = 1, e, zero = 0, HI = 0.75, HII = 0.01, HeI = 0.2399, HeII = 1e-5,
             HeIII = 1e-10, el = 0.01, HM = 1e-10, H2I = 1e-4, H2II = 1e-10, T0, T1;
    e = 1.0e4 / get_temperature_units(&u) / (2.0 / 3.0) / 1.2;
    grackle_field_data f;
    gr_initialize_field_data(&f);
    f.grid_rank = 3; f.grid_dimension = dim; f.grid_start = start; f.grid_end = end;
    f.density = &rho; f.internal_energy = &e;
    f.x_velocity = f.y_velocity = f.z_velocity = &zero;
    f.HI_density = &HI; f.HII_density = &HII; f.HeI_density = &HeI;
    f.HeII_density = &HeII; f.HeIII_density = &HeIII; f.e_density = &el;
    f.HM_density = &HM; f.H2I_density = &H2I; f.H2II_density = &H2II;

    if (!calculate_temperature(&u, &f, &T0)) return 1;
    if (!solve_chemistry(&u, &f, 0.01)) return 1;
    if (!calculate_temperature(&u, &f, &T1)) return 1;
    printf("T: %.1f K -> %.1f K, H2 fraction %.3e, e- %.3e\n", T0, T1, H2I, el);
    int ok = isfinite(T1) && T1 > 10 && T1 <= T0 && H2I > 0 && fabs(HI + HII - 0.76) < 0.01;
    printf("%s\n", ok ? "check: OK" : "check: FAILED");
    return !ok;
}
