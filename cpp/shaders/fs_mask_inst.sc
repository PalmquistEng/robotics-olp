$input v_normal, v_instanceData

#include <bgfx_shader.sh>

void main()
{
	float flags = v_instanceData.w;
	float isSel = step(0.5, flags) * step(flags, 1.5);
	float isHov = step(1.5, flags);
	gl_FragColor = vec4(isSel, isHov, 0.0, 1.0);
}
