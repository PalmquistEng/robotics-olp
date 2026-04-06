$input v_normal, v_instanceData

#include <bgfx_shader.sh>

void main()
{
	gl_FragColor = vec4(v_instanceData.xyz, 1.0);
}
