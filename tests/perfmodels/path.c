/* StarPU --- Runtime system for heterogeneous multicore architectures.
 *
 * Copyright (C) 2022-2026  University of Bordeaux, CNRS (LaBRI UMR 5800), Inria
 *
 * StarPU is free software; you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation; either version 2.1 of the License, or (at
 * your option) any later version.
 *
 * StarPU is distributed in the hope that it will be useful, but
 * WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 *
 * See the GNU Lesser General Public License in COPYING.LGPL for more details.
 */

#include <starpu.h>
#include "../helper.h"
#include <core/perfmodel/perfmodel.h>

#if !defined(STARPU_HAVE_UNSETENV) || !defined(STARPU_HAVE_SETENV)
#warning unsetenv or setenv are not defined. Skipping test
int main(void)
{
	return STARPU_TEST_SKIPPED;
}
#else

void *_set_sampling_dir(char *sampling_dir, size_t s)
{
	char *tpath = starpu_getenv("TMPDIR");
	if (!tpath)
		tpath = starpu_getenv("TEMP");
	if (!tpath)
		tpath = starpu_getenv("TMP");
	if (!tpath)
		tpath = "/tmp";
	snprintf(sampling_dir, s, "%s/starpu_sampling_XXXXXX", tpath);
	return _starpu_mkdtemp(sampling_dir);
}

void randomstring(char *name, int nb)
{
	int n;

	for(n = 0; n < nb-1 ; n++)
                name[n] = 'a' + starpu_lrand48() % 26;

	name[nb-1]='\0';
}

int do_test(const char *test_name, const char *bus_dir, const char *codelet_dir, const char *model_name)
{
	int ret;
	char hostname[10];
        struct starpu_conf conf;

	FPRINTF(stderr, "\nTesting %s with <%s> and <%s>\n", test_name, bus_dir, codelet_dir);

	randomstring(hostname, 10);
	setenv("STARPU_HOSTNAME", hostname, 1);

        starpu_conf_init(&conf);
        starpu_conf_noworker(&conf);
        conf.ncpus = -1;
        conf.nmpi_sc = -1;
        conf.ntcpip_sc = -1;

	ret = starpu_init(&conf);
	if (ret == -ENODEV) return STARPU_TEST_SKIPPED;
	STARPU_CHECK_RETURN_VALUE(ret, "starpu_init");

	{
		char filename[1024];
		struct stat statbuf;
		snprintf(filename, 1024, "%s/bus/%s.config", bus_dir, hostname);
		ret = stat(filename, &statbuf);
		if (ret != 0)
		{
			FPRINTF(stderr, "Performance model file <%s> for bus benchmarking is not available\n", filename);
			starpu_shutdown();
			return  1;
		}
		else
		{
			FPRINTF(stderr, "Performance model file <%s> for bus benchmarking is valid\n", filename);
		}
	}

	// create performance model file for codelet
	char _codelet_dir[512];
	snprintf(_codelet_dir, 512, "%s/codelets/%d", codelet_dir, _STARPU_PERFMODEL_VERSION);
	_starpu_mkpath_and_check(_codelet_dir, S_IRWXU);
	char codelet_model[1024];
	snprintf(codelet_model, 1024, "%s/%s.%s", _codelet_dir, model_name, hostname);
	FILE *output = fopen(codelet_model, "w");
	if (output == NULL)
	{
		FPRINTF(stderr, "Cannot create performance model file <%s> for codelet <%s>\n", codelet_model, model_name);
		starpu_shutdown();
		return  1;
	}

	fprintf(output, "##################\n");
	fprintf(output, "# Performance Model Version\n");
	fprintf(output, "45\n");
	fclose(output);

	char *path;
	path = starpu_perfmodel_get_model_apath(model_name);
	if (strlen(path) == 0)
	{
		FPRINTF(stderr, "Performance model file <%s> for codelet <%s> is not available\n", path, model_name);
		starpu_shutdown();
		free(path);
		return  1;
	}
	else
	{
		if (strcmp(path, codelet_model) != 0)
		{
			FPRINTF(stderr, "Performance model file <%s> for codelet <%s> is not at expected location <%s>\n", path, model_name, codelet_model);
			starpu_shutdown();
			free(path);
			return  1;
		}
	}

	{
		char long_xpath[1024] = {0};
		char short_xpath[10] = {0};
		starpu_perfmodel_get_model_path(model_name, long_xpath, 1024);
		starpu_perfmodel_get_model_path(model_name, short_xpath, 10);
		STARPU_ASSERT_MSG(strncmp(path, long_xpath, 1024) == 0, "Strings <%s> and <%s> should be the same\n", path, long_xpath);
		STARPU_ASSERT_MSG(strncmp(path, short_xpath, 10) == 0, "Strings <%s> and <%s> should be the same for the first 10 characters\n", path, short_xpath);
	}

	FPRINTF(stderr, "Performance model file <%s> for codelet <%s> is valid\n", path, model_name);
	starpu_shutdown();
	free(path);
	return  0;
}

int main(void)
{
	char sampling_dir[256];
	int global_ret = 0;
	int ret;

	unsetenv("STARPU_PERF_MODEL_DIR");
	unsetenv("STARPU_PERF_MODEL_PATH");

	starpu_srand48((long int)time(NULL));

	_set_sampling_dir(sampling_dir, sizeof(sampling_dir));

	{
		char perf_model_dir[512];
		snprintf(perf_model_dir, 512, "%s/sampling", sampling_dir);
		setenv("STARPU_PERF_MODEL_DIR", perf_model_dir, 1);

		ret = do_test("STARPU_PERF_MODEL_DIR", perf_model_dir, perf_model_dir, "mymodel");
		if (ret == STARPU_TEST_SKIPPED) return ret;
		global_ret += ret;
		unsetenv("STARPU_PERF_MODEL_DIR");
	}

	char starpu_home[512];

	{
		snprintf(starpu_home, 512, "%s/.starpu/sampling", sampling_dir);
		setenv("STARPU_HOME", sampling_dir, 1);

		ret = do_test("STARPU_HOME", starpu_home, starpu_home, "mymodel");
		if (ret == STARPU_TEST_SKIPPED) return ret;
		global_ret += ret;
	}

	{
		char perf_model_path[512];
		snprintf(perf_model_path, 512, "%s/sampling", sampling_dir);
		setenv("STARPU_PERF_MODEL_PATH", perf_model_path, 1);

		ret = do_test("STARPU_PERF_MODEL_PATH", starpu_home, perf_model_path, "mymodel2");
		if (ret == STARPU_TEST_SKIPPED) return ret;
		global_ret += ret;
	}

	return global_ret;
}
#endif
