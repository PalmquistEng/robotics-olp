$input a_position, a_normal, i_data0, i_data1, i_data2, i_data3, i_data4
$output v_normal, v_instanceData

#include <bgfx_shader.sh>

void main()
{
	mat4 model;
	model[0] = i_data0;
	model[1] = i_data1;
	model[2] = i_data2;
	model[3] = i_data3;

	// Instance data is raw row-major (no bgfx transpose), so use
	// row-vector multiply: v * M  instead of  M * v
	vec4 worldPos = mul(vec4(a_position, 1.0), model);
	gl_Position = mul(u_viewProj, worldPos);
	v_normal = mul(vec4(a_normal, 0.0), model).xyz;
	v_instanceData = i_data4;
}
